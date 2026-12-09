//! Transactional DDR5 `(Expert + Router + Optimizer)` snapshots and continuous
//! task-vector dampening (`theta_old + alpha * delta`).

use crate::model::gated_experts::GatedExpertBank;
use crate::model::parts::ThinkingCoreModel;

/// Compact per-parameter optimizer moment state (mirrors fused AdamW on active expert).
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizerState {
    pub step: u64,
    pub exp_avg: Vec<f32>,
    pub exp_avg_sq: Vec<f32>,
}

impl OptimizerState {
    pub fn zeros(num_params: usize) -> Self {
        Self {
            step: 0,
            exp_avg: vec![0.0; num_params],
            exp_avg_sq: vec![0.0; num_params],
        }
    }
}

/// Atomic in-RAM snapshot capturing both active expert/router weights AND optimizer
/// moments so a rollback never leaves poisoned AdamW momentum behind.
#[derive(Debug, Clone, PartialEq)]
pub struct TransactionalSnapshot {
    pub bank: GatedExpertBank,
    pub optimizer: OptimizerState,
}

impl TransactionalSnapshot {
    pub fn capture(bank: &GatedExpertBank, optimizer: &OptimizerState) -> Self {
        Self {
            bank: bank.clone(),
            optimizer: optimizer.clone(),
        }
    }

    /// Restores both weights and optimizer moments atomically.
    pub fn restore_into(&self, bank: &mut GatedExpertBank, optimizer: &mut OptimizerState) {
        *bank = self.bank.clone();
        *optimizer = self.optimizer.clone();
    }

    /// Applies continuous task-vector dampening: `theta = theta_old + alpha * (theta_cand - theta_old)`.
    pub fn apply_alpha_dampening(
        &self,
        candidate_bank: &mut GatedExpertBank,
        alpha: f32,
    ) -> Result<(), String> {
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(format!(
                "Invalid dampening factor alpha={alpha}: must be finite and within [0.0, 1.0]."
            ));
        }
        if self.bank.experts.len() != candidate_bank.experts.len() {
            return Err("Cannot dampen across mismatched expert slot counts.".to_string());
        }
        if self.bank.router_bias.len() != candidate_bank.router_bias.len()
            || self.bank.router_weight.data.len() != candidate_bank.router_weight.data.len()
        {
            return Err("Cannot dampen across mismatched router shapes.".to_string());
        }
        for (old_e, cand_e) in self.bank.experts.iter().zip(candidate_bank.experts.iter_mut()) {
            for (o, c) in old_e.a.data.iter().zip(cand_e.a.data.iter_mut()) {
                *c = *o + alpha * (*c - *o);
            }
            for (o, c) in old_e.b.data.iter().zip(cand_e.b.data.iter_mut()) {
                *c = *o + alpha * (*c - *o);
            }
        }
        for (o, c) in self
            .bank
            .router_weight
            .data
            .iter()
            .zip(candidate_bank.router_weight.data.iter_mut())
        {
            *c = *o + alpha * (*c - *o);
        }
        for (o, c) in self
            .bank
            .router_bias
            .iter()
            .zip(candidate_bank.router_bias.iter_mut())
        {
            *c = *o + alpha * (*c - *o);
        }
        Ok(())
    }
}

/// Atomic snapshot across ALL top-half (`split_layer..N`) gated expert banks
/// (`q_experts`, `o_experts`, `mlp_experts`) plus optimizer state.
#[derive(Debug, Clone, PartialEq)]
pub struct TopHalfSnapshot {
    pub split_layer: usize,
    pub q_snaps: Vec<TransactionalSnapshot>,
    pub o_snaps: Vec<TransactionalSnapshot>,
    pub mlp_snaps: Vec<TransactionalSnapshot>,
    pub optimizer: OptimizerState,
}

impl TopHalfSnapshot {
    pub fn capture(model: &ThinkingCoreModel, optimizer: &OptimizerState) -> Self {
        let empty_opt = OptimizerState::zeros(0);
        let mut q_snaps = Vec::new();
        let mut o_snaps = Vec::new();
        let mut mlp_snaps = Vec::new();
        for block in model.blocks.iter().skip(model.split_layer) {
            q_snaps.push(TransactionalSnapshot::capture(&block.q_experts, &empty_opt));
            o_snaps.push(TransactionalSnapshot::capture(&block.o_experts, &empty_opt));
            mlp_snaps.push(TransactionalSnapshot::capture(&block.mlp_experts, &empty_opt));
        }
        Self {
            split_layer: model.split_layer,
            q_snaps,
            o_snaps,
            mlp_snaps,
            optimizer: optimizer.clone(),
        }
    }

    pub fn restore_into(&self, model: &mut ThinkingCoreModel, optimizer: &mut OptimizerState) {
        let mut scratch_opt = OptimizerState::zeros(0);
        for (i, block) in model.blocks.iter_mut().skip(self.split_layer).enumerate() {
            self.q_snaps[i].restore_into(&mut block.q_experts, &mut scratch_opt);
            self.o_snaps[i].restore_into(&mut block.o_experts, &mut scratch_opt);
            self.mlp_snaps[i].restore_into(&mut block.mlp_experts, &mut scratch_opt);
        }
        *optimizer = self.optimizer.clone();
    }

    pub fn apply_alpha_dampening(
        &self,
        model: &mut ThinkingCoreModel,
        alpha: f32,
    ) -> Result<(), String> {
        for (i, block) in model.blocks.iter_mut().skip(self.split_layer).enumerate() {
            self.q_snaps[i].apply_alpha_dampening(&mut block.q_experts, alpha)?;
            self.o_snaps[i].apply_alpha_dampening(&mut block.o_experts, alpha)?;
            self.mlp_snaps[i].apply_alpha_dampening(&mut block.mlp_experts, alpha)?;
        }
        Ok(())
    }

    /// Number of expert slots present in the captured top-half layers.
    pub fn slot_count(&self) -> usize {
        self.mlp_snaps
            .last()
            .map(|s| s.bank.experts.len())
            .unwrap_or(0)
    }
}

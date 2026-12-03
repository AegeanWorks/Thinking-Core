//! Transactional DDR5 `(Expert + Router + Optimizer)` snapshots and continuous
//! task-vector dampening (`theta_old + alpha * delta`).

use crate::model::gated_experts::GatedExpertBank;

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

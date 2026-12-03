//! Hash-linked, non-destructive `WaveChain` with compact `ActiveSlotDelta` storage
//! and ancestor-replay reconstruction for multi-step quality rollback.
//!
//! - Standard micro-waves store ONLY the mutated `active_slot` + router matrices
//!   (`NodePayload::ActiveSlotDelta` — ~40x smaller in DDR5).
//! - Genesis, `AutoGrow` (slot count change), and `Tier2Milestone` nodes store
//!   `NodePayload::FullTopHalf(TopHalfSnapshot)`.
//! - `reconstruct_snapshot(version)` replays deltas from the nearest `FullTopHalf`
//!   ancestor forward so multi-slot rollbacks are 100% exact.
//! - Anchor-pinned eviction pins the head, latest `Tier15`/`Tier2` anchors, AND
//!   the nearest `FullTopHalf` base ancestor of every pinned node.

use std::collections::HashSet;

use crate::backend::Tensor2D;
use crate::engine::snapshot::{OptimizerState, TopHalfSnapshot};
use crate::model::gated_experts::{GatedExpertBank, LowRankExpert};

/// Highest verification tier passed by a wave node.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum VerificationTier {
    Tier1Kl = 1,
    Tier15Canary = 2,
    Tier2Milestone = 3,
}

/// Lifecycle status of a node in the hash-linked wave chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeStatus {
    Active,
    Quarantined,
}

/// Compact per-bank delta capturing only the mutated active expert slot + router.
#[derive(Debug, Clone, PartialEq)]
pub struct BankSlotDelta {
    pub slot_id: usize,
    pub expert: LowRankExpert,
    pub router_weight: Tensor2D,
    pub router_bias: Vec<f32>,
}

impl BankSlotDelta {
    fn capture(bank: &GatedExpertBank, slot_id: usize) -> Option<Self> {
        let expert = bank.experts.get(slot_id)?.clone();
        Some(Self {
            slot_id,
            expert,
            router_weight: bank.router_weight.clone(),
            router_bias: bank.router_bias.clone(),
        })
    }

    fn apply_to(&self, bank: &mut GatedExpertBank) -> Result<(), String> {
        let len = bank.experts.len();
        let dst = bank.experts.get_mut(self.slot_id).ok_or_else(|| {
            format!("ActiveSlotDelta slot {} out of bounds (len={len})", self.slot_id)
        })?;
        *dst = self.expert.clone();
        bank.router_weight = self.router_weight.clone();
        bank.router_bias = self.router_bias.clone();
        Ok(())
    }
}

/// Compact top-half delta (~40x smaller than full `TopHalfSnapshot` with 48 experts).
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveSlotDelta {
    pub active_slot: usize,
    pub q_deltas: Vec<BankSlotDelta>,
    pub o_deltas: Vec<BankSlotDelta>,
    pub mlp_deltas: Vec<BankSlotDelta>,
    pub optimizer: OptimizerState,
}

impl ActiveSlotDelta {
    pub fn from_top_half(snap: &TopHalfSnapshot, active_slot: usize) -> Option<Self> {
        let mut q_deltas = Vec::with_capacity(snap.q_snaps.len());
        let mut o_deltas = Vec::with_capacity(snap.o_snaps.len());
        let mut mlp_deltas = Vec::with_capacity(snap.mlp_snaps.len());
        for i in 0..snap.q_snaps.len() {
            q_deltas.push(BankSlotDelta::capture(&snap.q_snaps[i].bank, active_slot)?);
            o_deltas.push(BankSlotDelta::capture(&snap.o_snaps[i].bank, active_slot)?);
            mlp_deltas.push(BankSlotDelta::capture(&snap.mlp_snaps[i].bank, active_slot)?);
        }
        Some(Self {
            active_slot,
            q_deltas,
            o_deltas,
            mlp_deltas,
            optimizer: snap.optimizer.clone(),
        })
    }

    pub fn apply_to_snapshot(&self, base: &mut TopHalfSnapshot) -> Result<(), String> {
        for i in 0..base.q_snaps.len() {
            self.q_deltas[i].apply_to(&mut base.q_snaps[i].bank)?;
            self.o_deltas[i].apply_to(&mut base.o_snaps[i].bank)?;
            self.mlp_deltas[i].apply_to(&mut base.mlp_snaps[i].bank)?;
        }
        base.optimizer = self.optimizer.clone();
        Ok(())
    }
}

/// Compact storage payload for a `WaveNode`.
#[derive(Debug, Clone)]
pub enum NodePayload {
    FullTopHalf(TopHalfSnapshot),
    ActiveSlotDelta(ActiveSlotDelta),
}

/// One immutable node in the hash-linked wave chain.
#[derive(Debug, Clone)]
pub struct WaveNode {
    pub version: u64,
    /// Immutable historical parent version at commit time (provenance).
    pub parent_version: Option<u64>,
    /// Live rollback pointer spliced across evicted intermediate nodes.
    pub rollback_parent: Option<u64>,
    pub parent_hash: u64,
    pub content_hash: u64,
    pub kv_epoch: u64,
    pub active_slot: usize,
    pub slot_count: usize,
    pub verified_tier: VerificationTier,
    pub status: NodeStatus,
    pub source_task_ids: Vec<String>,
    pub payload: NodePayload,
}

/// Summary returned after rewinding the chain to a prior verified node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainRollbackReport {
    pub restored_version: u64,
    pub quarantined_versions: Vec<u64>,
    pub poisoned_task_ids: Vec<String>,
}

/// Computes a fast FNV-1a 64-bit structural chain hash over parent hash, metadata,
/// router matrices, and active/full expert weights.
pub fn compute_payload_hash(
    parent_hash: u64,
    version: u64,
    kv_epoch: u64,
    active_slot: usize,
    slot_count: usize,
    payload: &NodePayload,
) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&mut h, &parent_hash.to_le_bytes());
    mix(&mut h, &version.to_le_bytes());
    mix(&mut h, &kv_epoch.to_le_bytes());
    mix(&mut h, &(active_slot as u64).to_le_bytes());
    mix(&mut h, &(slot_count as u64).to_le_bytes());

    match payload {
        NodePayload::FullTopHalf(snapshot) => {
            mix(&mut h, &[1u8]);
            for snap in snapshot
                .q_snaps
                .iter()
                .chain(snapshot.o_snaps.iter())
                .chain(snapshot.mlp_snaps.iter())
            {
                for &v in &snap.bank.router_weight.data {
                    mix(&mut h, &v.to_bits().to_le_bytes());
                }
                for &v in &snap.bank.router_bias {
                    mix(&mut h, &v.to_bits().to_le_bytes());
                }
                for exp in &snap.bank.experts {
                    for &v in &exp.b.data {
                        mix(&mut h, &v.to_bits().to_le_bytes());
                    }
                }
            }
        }
        NodePayload::ActiveSlotDelta(delta) => {
            mix(&mut h, &[2u8]);
            for bd in delta
                .q_deltas
                .iter()
                .chain(delta.o_deltas.iter())
                .chain(delta.mlp_deltas.iter())
            {
                for &v in &bd.router_weight.data {
                    mix(&mut h, &v.to_bits().to_le_bytes());
                }
                for &v in &bd.router_bias {
                    mix(&mut h, &v.to_bits().to_le_bytes());
                }
                for &v in &bd.expert.b.data {
                    mix(&mut h, &v.to_bits().to_le_bytes());
                }
            }
        }
    }
    h
}

/// Non-destructive, anchor-pinned hash-linked chain of committed wave snapshots.
#[derive(Debug, Clone)]
pub struct WaveChain {
    nodes: Vec<WaveNode>,
    head_version: u64,
    next_version: u64,
    max_nodes: usize,
}

impl WaveChain {
    /// Creates a new wave chain seeded with Wave 0 (baseline `Tier2Milestone` full anchor).
    pub fn new(
        genesis_snapshot: TopHalfSnapshot,
        kv_epoch: u64,
        active_slot: usize,
        max_nodes: usize,
    ) -> Self {
        let slot_count = genesis_snapshot.slot_count();
        let payload = NodePayload::FullTopHalf(genesis_snapshot);
        let content_hash = compute_payload_hash(0, 0, kv_epoch, active_slot, slot_count, &payload);
        let genesis = WaveNode {
            version: 0,
            parent_version: None,
            rollback_parent: None,
            parent_hash: 0,
            content_hash,
            kv_epoch,
            active_slot,
            slot_count,
            verified_tier: VerificationTier::Tier2Milestone,
            status: NodeStatus::Active,
            source_task_ids: Vec::new(),
            payload,
        };
        Self {
            nodes: vec![genesis],
            head_version: 0,
            next_version: 1,
            max_nodes: max_nodes.max(4),
        }
    }

    pub fn head_version(&self) -> u64 {
        self.head_version
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn get(&self, version: u64) -> Option<&WaveNode> {
        self.nodes.iter().find(|n| n.version == version)
    }

    /// Appends a new committed node branching from `head_version`.
    /// Stores compact `ActiveSlotDelta` when slot count is unchanged and tier < `Tier2Milestone`,
    /// otherwise stores a `FullTopHalf` keyframe.
    pub fn commit_node(
        &mut self,
        snapshot: TopHalfSnapshot,
        kv_epoch: u64,
        active_slot: usize,
        verified_tier: VerificationTier,
        source_task_ids: Vec<String>,
    ) -> u64 {
        let parent_version = self.head_version;
        let (parent_hash, parent_slots) = self
            .get(parent_version)
            .map(|n| (n.content_hash, n.slot_count))
            .unwrap_or((0, 0));
        let version = self.next_version;
        self.next_version += 1;

        let slot_count = snapshot.slot_count();
        let use_delta = slot_count == parent_slots && verified_tier < VerificationTier::Tier2Milestone;
        let payload = if use_delta {
            match ActiveSlotDelta::from_top_half(&snapshot, active_slot) {
                Some(delta) => NodePayload::ActiveSlotDelta(delta),
                None => NodePayload::FullTopHalf(snapshot),
            }
        } else {
            NodePayload::FullTopHalf(snapshot)
        };
        let content_hash =
            compute_payload_hash(parent_hash, version, kv_epoch, active_slot, slot_count, &payload);

        self.nodes.push(WaveNode {
            version,
            parent_version: Some(parent_version),
            rollback_parent: Some(parent_version),
            parent_hash,
            content_hash,
            kv_epoch,
            active_slot,
            slot_count,
            verified_tier,
            status: NodeStatus::Active,
            source_task_ids,
            payload,
        });
        self.head_version = version;
        self.evict_unpinned_if_full();
        version
    }

    /// Promotes the current head node to a higher verification tier (`Tier15` / `Tier2`).
    pub fn mark_head_verified(&mut self, tier: VerificationTier) -> Result<(), String> {
        let head = self.head_version;
        let node = self
            .nodes
            .iter_mut()
            .find(|n| n.version == head)
            .ok_or_else(|| format!("Head version {head} missing from WaveChain"))?;
        if tier > node.verified_tier {
            node.verified_tier = tier;
        }
        Ok(())
    }

    /// Reconstructs the exact `TopHalfSnapshot` for `target_version` by walking back
    /// to its nearest `FullTopHalf` keyframe ancestor and replaying intermediate deltas.
    pub fn reconstruct_snapshot(&self, target_version: u64) -> Result<TopHalfSnapshot, String> {
        let mut chain_versions = Vec::new();
        let mut cur = Some(target_version);
        let mut base_snap: Option<TopHalfSnapshot> = None;

        while let Some(v) = cur {
            let node = self
                .get(v)
                .ok_or_else(|| format!("Broken chain during reconstruction: version {v} missing"))?;
            match &node.payload {
                NodePayload::FullTopHalf(snap) => {
                    base_snap = Some(snap.clone());
                    break;
                }
                NodePayload::ActiveSlotDelta(_) => {
                    chain_versions.push(v);
                    cur = node.parent_version;
                }
            }
        }

        let mut acc = base_snap.ok_or_else(|| {
            format!("No FullTopHalf keyframe ancestor found for version {target_version}")
        })?;
        for &v in chain_versions.iter().rev() {
            if let Some(NodePayload::ActiveSlotDelta(delta)) = self.get(v).map(|n| &n.payload) {
                delta.apply_to_snapshot(&mut acc)?;
            }
        }
        Ok(acc)
    }

    /// Non-destructively rolls back the active head to the most recent ancestor
    /// verified at `>= min_tier`, reconstructing its exact `TopHalfSnapshot`.
    pub fn rollback_to_last_verified(
        &mut self,
        min_tier: VerificationTier,
    ) -> Result<(TopHalfSnapshot, usize, ChainRollbackReport), String> {
        let mut quarantined_versions = Vec::new();
        let mut poisoned_task_ids = Vec::new();
        let mut cur = Some(self.head_version);
        let mut target_version: Option<u64> = None;

        while let Some(v) = cur {
            let node = self
                .get(v)
                .ok_or_else(|| format!("Broken chain link: version {v} not found"))?;
            if node.status == NodeStatus::Active && node.verified_tier >= min_tier {
                target_version = Some(v);
                break;
            }
            quarantined_versions.push(v);
            poisoned_task_ids.extend(node.source_task_ids.iter().cloned());
            cur = node.rollback_parent;
        }

        let restored_version = target_version.ok_or_else(|| {
            format!("No active ancestor verified at >= {min_tier:?} found in WaveChain")
        })?;

        let restored_snap = self.reconstruct_snapshot(restored_version)?;
        let restored_slot = self
            .get(restored_version)
            .map(|n| n.active_slot)
            .unwrap_or(0);

        for &qv in &quarantined_versions {
            if let Some(n) = self.nodes.iter_mut().find(|n| n.version == qv) {
                n.status = NodeStatus::Quarantined;
            }
        }
        self.head_version = restored_version;

        Ok((
            restored_snap,
            restored_slot,
            ChainRollbackReport {
                restored_version,
                quarantined_versions,
                poisoned_task_ids,
            },
        ))
    }

    /// Verifies every retained node's content hash and parent hash link.
    pub fn verify_chain_integrity(&self) -> Result<(), String> {
        for node in &self.nodes {
            let expected = compute_payload_hash(
                node.parent_hash,
                node.version,
                node.kv_epoch,
                node.active_slot,
                node.slot_count,
                &node.payload,
            );
            if node.content_hash != expected {
                return Err(format!(
                    "Chain integrity failure at version {}: hash mismatch",
                    node.version
                ));
            }
            if let Some(pv) = node.parent_version {
                if let Some(parent) = self.get(pv) {
                    if node.parent_hash != parent.content_hash {
                        return Err(format!(
                            "Chain parent link mismatch at version {} -> parent {}",
                            node.version, pv
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Collects the dependency chain back to the nearest `FullTopHalf` keyframe for `start_version`.
    fn collect_reconstruction_deps(&self, start_version: u64, pinned: &mut HashSet<u64>) {
        let mut cur = Some(start_version);
        while let Some(v) = cur {
            if !pinned.insert(v) {
                break;
            }
            match self.get(v) {
                Some(n) => match n.payload {
                    NodePayload::FullTopHalf(_) => break,
                    NodePayload::ActiveSlotDelta(_) => cur = n.parent_version,
                },
                None => break,
            }
        }
    }

    /// Anchor-pinned eviction: NEVER evicts the current head, latest active
    /// `Tier15Canary` / `Tier2Milestone` anchors, OR any ancestor delta/keyframe
    /// required to reconstruct those pinned nodes.
    fn evict_unpinned_if_full(&mut self) {
        while self.nodes.len() > self.max_nodes {
            let mut pinned = HashSet::new();
            self.collect_reconstruction_deps(self.head_version, &mut pinned);

            if let Some(v15) = self
                .nodes
                .iter()
                .rev()
                .find(|n| n.status == NodeStatus::Active && n.verified_tier == VerificationTier::Tier15Canary)
                .map(|n| n.version)
            {
                self.collect_reconstruction_deps(v15, &mut pinned);
            }
            if let Some(v2) = self
                .nodes
                .iter()
                .rev()
                .find(|n| n.status == NodeStatus::Active && n.verified_tier == VerificationTier::Tier2Milestone)
                .map(|n| n.version)
            {
                self.collect_reconstruction_deps(v2, &mut pinned);
            }

            let victim_idx = self
                .nodes
                .iter()
                .position(|n| n.status == NodeStatus::Quarantined && !pinned.contains(&n.version))
                .or_else(|| self.nodes.iter().position(|n| !pinned.contains(&n.version)));

            match victim_idx {
                Some(idx) => {
                    let evicted = self.nodes.remove(idx);
                    // Splice any surviving child's rollback_parent across the evicted node
                    // and preserve evicted source_task_ids so no poisoned tasks are lost.
                    for node in &mut self.nodes {
                        if node.rollback_parent == Some(evicted.version) {
                            node.rollback_parent = evicted.rollback_parent;
                            for tid in &evicted.source_task_ids {
                                if !node.source_task_ids.contains(tid) {
                                    node.source_task_ids.push(tid.clone());
                                }
                            }
                        }
                    }
                }
                None => {
                    // All retained nodes are pinned as delta ancestors of the current head:
                    // materialize `head_version` as a FullTopHalf keyframe to break the long
                    // delta chain so intermediate unverified deltas can be safely evicted.
                    if let Ok(full_head) = self.reconstruct_snapshot(self.head_version) {
                        if let Some(head_node) =
                            self.nodes.iter_mut().find(|n| n.version == self.head_version)
                        {
                            if matches!(head_node.payload, NodePayload::ActiveSlotDelta(_)) {
                                head_node.payload = NodePayload::FullTopHalf(full_head);
                                head_node.content_hash = compute_payload_hash(
                                    head_node.parent_hash,
                                    head_node.version,
                                    head_node.kv_epoch,
                                    head_node.active_slot,
                                    head_node.slot_count,
                                    &head_node.payload,
                                );
                                continue;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
}

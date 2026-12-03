//! Hash-linked, non-destructive `WaveChain` for multi-step quality rollback.
//!
//! Pure Functional Core (zero I/O, zero VRAM overhead):
//! - Stores full `TopHalfSnapshot` nodes in DDR5 so rolling back across an
//!   `AutoGrow` event restores exact router shapes, slot counts, and optimizer state.
//! - Uses **anchor-pinned eviction** so the current head and latest verified
//!   (`Tier15` / `Tier2`) anchors are never evicted by a long unverified streak.
//! - Tracks `source_task_ids` per node so rolling back a regressed branch returns
//!   all poisoned task IDs for automatic quarantine in `PrioritizedReplayBuffer`.

use crate::engine::snapshot::TopHalfSnapshot;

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

/// One immutable node in the hash-linked wave chain.
#[derive(Debug, Clone)]
pub struct WaveNode {
    pub version: u64,
    pub parent_version: Option<u64>,
    pub parent_hash: u64,
    pub content_hash: u64,
    pub kv_epoch: u64,
    pub active_slot: usize,
    pub slot_count: usize,
    pub verified_tier: VerificationTier,
    pub status: NodeStatus,
    pub source_task_ids: Vec<String>,
    pub snapshot: TopHalfSnapshot,
}

/// Summary returned after rewinding the chain to a prior verified node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChainRollbackReport {
    pub restored_version: u64,
    pub quarantined_versions: Vec<u64>,
    pub poisoned_task_ids: Vec<String>,
}

/// Computes a fast FNV-1a 64-bit structural chain hash over parent hash, metadata,
/// router matrices, and expert weights.
pub fn compute_node_hash(
    parent_hash: u64,
    version: u64,
    kv_epoch: u64,
    active_slot: usize,
    snapshot: &TopHalfSnapshot,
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
    mix(&mut h, &(snapshot.slot_count() as u64).to_le_bytes());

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
    /// Creates a new wave chain seeded with Wave 0 (baseline `Tier2Milestone` anchor).
    pub fn new(
        genesis_snapshot: TopHalfSnapshot,
        kv_epoch: u64,
        active_slot: usize,
        max_nodes: usize,
    ) -> Self {
        let slot_count = genesis_snapshot.slot_count();
        let content_hash = compute_node_hash(0, 0, kv_epoch, active_slot, &genesis_snapshot);
        let genesis = WaveNode {
            version: 0,
            parent_version: None,
            parent_hash: 0,
            content_hash,
            kv_epoch,
            active_slot,
            slot_count,
            verified_tier: VerificationTier::Tier2Milestone,
            status: NodeStatus::Active,
            source_task_ids: Vec::new(),
            snapshot: genesis_snapshot,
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

    /// Appends a new committed node branching from the current `head_version`.
    pub fn commit_node(
        &mut self,
        snapshot: TopHalfSnapshot,
        kv_epoch: u64,
        active_slot: usize,
        verified_tier: VerificationTier,
        source_task_ids: Vec<String>,
    ) -> u64 {
        let parent_version = self.head_version;
        let parent_hash = self
            .get(parent_version)
            .map(|n| n.content_hash)
            .unwrap_or(0);
        let version = self.next_version;
        self.next_version += 1;

        let slot_count = snapshot.slot_count();
        let content_hash = compute_node_hash(parent_hash, version, kv_epoch, active_slot, &snapshot);

        self.nodes.push(WaveNode {
            version,
            parent_version: Some(parent_version),
            parent_hash,
            content_hash,
            kv_epoch,
            active_slot,
            slot_count,
            verified_tier,
            status: NodeStatus::Active,
            source_task_ids,
            snapshot,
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

    /// Non-destructively rolls back the active head to the most recent ancestor
    /// verified at `>= min_tier`, quarantining all intermediate versions and
    /// returning their `source_task_ids` for replay-buffer quarantine.
    pub fn rollback_to_last_verified(
        &mut self,
        min_tier: VerificationTier,
    ) -> Result<(WaveNode, ChainRollbackReport), String> {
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
            cur = node.parent_version;
        }

        let restored_version = target_version.ok_or_else(|| {
            format!("No active ancestor verified at >= {min_tier:?} found in WaveChain")
        })?;

        for &qv in &quarantined_versions {
            if let Some(n) = self.nodes.iter_mut().find(|n| n.version == qv) {
                n.status = NodeStatus::Quarantined;
            }
        }
        self.head_version = restored_version;
        let restored = self
            .get(restored_version)
            .cloned()
            .ok_or_else(|| "Restored version disappeared".to_string())?;

        Ok((
            restored,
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
            let expected = compute_node_hash(
                node.parent_hash,
                node.version,
                node.kv_epoch,
                node.active_slot,
                &node.snapshot,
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

    /// Anchor-pinned eviction: NEVER evicts the current head or the latest active
    /// `Tier15Canary` / `Tier2Milestone` verified anchors.
    fn evict_unpinned_if_full(&mut self) {
        while self.nodes.len() > self.max_nodes {
            let latest_t15 = self
                .nodes
                .iter()
                .rev()
                .find(|n| n.status == NodeStatus::Active && n.verified_tier == VerificationTier::Tier15Canary)
                .map(|n| n.version);
            let latest_t2 = self
                .nodes
                .iter()
                .rev()
                .find(|n| n.status == NodeStatus::Active && n.verified_tier == VerificationTier::Tier2Milestone)
                .map(|n| n.version);

            let is_pinned = |v: u64| {
                v == self.head_version || Some(v) == latest_t15 || Some(v) == latest_t2
            };

            // Prefer evicting oldest quarantined node, else oldest unpinned node.
            let victim_idx = self
                .nodes
                .iter()
                .position(|n| n.status == NodeStatus::Quarantined && !is_pinned(n.version))
                .or_else(|| self.nodes.iter().position(|n| !is_pinned(n.version)));

            match victim_idx {
                Some(idx) => {
                    self.nodes.remove(idx);
                }
                None => break,
            }
        }
    }
}

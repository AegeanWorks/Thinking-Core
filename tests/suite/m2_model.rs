use thinking_core::backend::{CpuBackend, Tensor2D};
use thinking_core::model::gated_experts::GatedExpertBank;
use thinking_core::model::loader::parse_safetensors_header;
use thinking_core::model::parts::ThinkingCoreModel;
use thinking_core::types::ModelConfig;

#[test]
fn zero_init_expert_birth_produces_exact_zero_output_delta() {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let x = Tensor2D::seeded(3, cfg.hidden_size, 42, 0.5);

    let before = model.forward(&b, &x, 0).unwrap();
    let new_slot = model.spawn_expert_slot("rust-systems", false);
    assert_eq!(new_slot, 2);
    let after = model.forward(&b, &x, 0).unwrap();

    let diff = before.max_abs_diff(&after).unwrap();
    assert!(
        diff < 1e-6,
        "Zero-init expert birth must not alter existing outputs: max_abs_diff={diff}"
    );
}

#[test]
fn split_bottom_and_top_half_forward_matches_full_forward_exactly() {
    let b = CpuBackend;
    let cfg = ModelConfig::micro_test();
    let mut model_full = ThinkingCoreModel::new_seeded(cfg.clone(), 4, 2);
    let mut model_split = model_full.clone();
    let x = Tensor2D::seeded(4, cfg.hidden_size, 123, 0.4);

    let full = model_full.forward(&b, &x, 0).unwrap();
    let mid = model_split.forward_bottom_half(&b, &x, 0).unwrap();
    let split = model_split.forward_top_half(&b, &mid, 0).unwrap();

    let diff = full.max_abs_diff(&split).unwrap();
    assert!(diff < 1e-6, "Split forward diverged from full forward: {diff}");
}

#[test]
fn gated_expert_bank_routing_entropy_masking_and_dead_slot_pruning() {
    let b = CpuBackend;
    let mut bank = GatedExpertBank::new(8, 8, 4, 1, 2);
    // Give slot 0 a strong bias and non-zero B so it produces measurable output.
    bank.router_bias[0] = 4.0;
    bank.experts[0].b = Tensor2D::seeded(4, 8, 7, 0.3);

    let h = Tensor2D::seeded(4, 8, 19, 0.5);
    let (out_unmasked, probs) = bank.forward(&b, &h).unwrap();
    assert!(GatedExpertBank::load_balance_loss(&probs) > 0.0);
    assert!(bank.experts[0].meta.routing_hits == 4);
    assert!(bank.experts[1].meta.routing_hits == 0);

    // Masking slot 0 removes its contribution cleanly (ablation non-interference).
    bank.masked_slot = Some(0);
    let (out_masked, _) = bank.forward(&b, &h).unwrap();
    assert!(out_masked.max_abs_diff(&Tensor2D::zeros(4, 8)).unwrap() < 1e-6);
    assert!(out_unmasked.max_abs_diff(&out_masked).unwrap() > 1e-3);
    bank.masked_slot = None;

    // Pruning dead slot 1 (0 hits) leaves only active slot 0.
    let pruned = bank.prune_dead_slots(1);
    assert_eq!(pruned, 1);
    assert_eq!(bank.experts.len(), 1);
    assert_eq!(bank.routing_entropy(), 0.0);
}

#[test]
fn safetensors_header_parser_reads_valid_payload_offset() {
    let json = br#"{"model.norm.weight":{"dtype":"BF16","shape":[2048],"data_offsets":[0,4096]}}"#;
    let mut buf = Vec::new();
    buf.extend_from_slice(&(json.len() as u64).to_le_bytes());
    buf.extend_from_slice(json);
    buf.extend_from_slice(&[0u8; 16]);

    let parsed = parse_safetensors_header(&buf).unwrap();
    assert_eq!(parsed.data_offset, 8 + json.len());
    assert!(parsed.header_json.contains("model.norm.weight"));
}

#[test]
fn gqa_block_shapes_and_incremental_kv_cache_match_full_forward() {
    use thinking_core::model::parts::{LayerKvCache, TransformerBlock};

    let b = CpuBackend;
    let cfg = ModelConfig::micro_test(); // 4 Q heads, 2 KV heads, head_dim=8 -> kv_dim=16
    let mut block_full = TransformerBlock::new_seeded(&cfg, 0, 4, 2);
    let mut block_inc = block_full.clone();

    assert_eq!(block_full.w_k.cols, cfg.num_key_value_heads * cfg.head_dim);
    assert_eq!(block_full.w_v.cols, cfg.num_key_value_heads * cfg.head_dim);

    let x_all = Tensor2D::seeded(6, cfg.hidden_size, 88, 0.4);
    let out_full = block_full.forward(&b, &x_all, 0).unwrap();

    // Prefill first 4 tokens, then decode last 2 tokens incrementally using LayerKvCache.
    let x_pre = Tensor2D::new(4, cfg.hidden_size, x_all.data[0..4 * cfg.hidden_size].to_vec()).unwrap();
    let x_suf = Tensor2D::new(2, cfg.hidden_size, x_all.data[4 * cfg.hidden_size..].to_vec()).unwrap();
    let mut kv = LayerKvCache::empty(cfg.num_key_value_heads * cfg.head_dim);

    let _out_pre = block_inc.forward_with_kv(&b, &x_pre, 0, Some(&mut kv)).unwrap();
    assert_eq!(kv.seq_len(), 4);
    let out_suf = block_inc.forward_with_kv(&b, &x_suf, 4, Some(&mut kv)).unwrap();
    assert_eq!(kv.seq_len(), 6);

    let expected_suf = Tensor2D::new(2, cfg.hidden_size, out_full.data[4 * cfg.hidden_size..].to_vec()).unwrap();
    let diff = expected_suf.max_abs_diff(&out_suf).unwrap();
    assert!(diff < 1e-5, "Incremental GQA Split-KV diverged from full forward: {diff}");
}

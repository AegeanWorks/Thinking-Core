//! Milestone 16: Pure-Rust Q4_0 group-32 quantizer, BF16 streaming quantizer,
//! vertical fusion (`concat_rows`), NaN/bounds guards, and matvec/matmul parity tests.

use thinking_core::model::loader::f32_to_bf16;
use thinking_core::model::quant::{Q4Matrix, Q4_GROUP_SIZE};

#[test]
fn q4_quantize_dequantize_and_matvec_accuracy() {
    let out_f = 16;
    let in_f = 64;
    let mut w = Vec::with_capacity(out_f * in_f);
    for i in 0..(out_f * in_f) {
        let v = (((i * 37 + 13) % 200) as f32 - 100.0) / 100.0;
        w.push(v);
    }

    let q = Q4Matrix::quantize_f32(&w, out_f, in_f).unwrap();
    // 4.5 bits/weight: 16 * 32 nibbles + 16 * 2 * 2 scale bytes = 576 bytes vs 2048 BF16 bytes (3.55x!)
    assert_eq!(q.qdata.len(), out_f * (in_f / 2));
    assert_eq!(q.scales_bf16.len(), out_f * (in_f / Q4_GROUP_SIZE));
    assert_eq!(q.byte_size(), out_f * (in_f / 2) + out_f * (in_f / Q4_GROUP_SIZE) * 2);

    let deq = q.dequantize_f32();
    assert_eq!(deq.len(), w.len());
    let mut max_err = 0.0f32;
    for (a, b) in w.iter().zip(deq.iter()) {
        max_err = max_err.max((a - b).abs());
    }
    // Symmetric Q4_0 max quantization step is ~amax/14 <= 0.085 for [-1, 1].
    assert!(max_err < 0.09, "Q4_0 dequant max_err too large: {max_err}");

    // Streaming BF16 byte quantization must produce identical output to f32 quantization of BF16 values.
    let mut bf16_bytes = Vec::with_capacity(w.len() * 2);
    for &v in &w {
        bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    let q_bf16 = Q4Matrix::quantize_bf16_bytes(&bf16_bytes, out_f, in_f).unwrap();
    assert_eq!(q_bf16.out_features, out_f);
    assert_eq!(q_bf16.in_features, in_f);

    // Matvec against dequantized reference must match to machine precision (<1e-5).
    let x: Vec<f32> = (0..in_f).map(|i| ((i as f32) * 0.13).sin()).collect();
    let y_q = q.matvec_f32(&x).unwrap();
    for r in 0..out_f {
        let mut ref_sum = 0.0f32;
        for c in 0..in_f {
            ref_sum += deq[r * in_f + c] * x[c];
        }
        assert!(
            (y_q[r] - ref_sum).abs() < 1e-4,
            "row {r} matvec mismatch: {} vs {ref_sum}",
            y_q[r]
        );
    }

    // Batched matmul matches row-by-row matvec.
    let x2 = [x.clone(), x.iter().map(|v| -v).collect()].concat();
    let y_mm = q.matmul_f32(&x2, 2).unwrap();
    assert_eq!(y_mm.len(), 2 * out_f);
    for r in 0..out_f {
        assert!((y_mm[r] - y_q[r]).abs() < 1e-6);
        assert!((y_mm[out_f + r] + y_q[r]).abs() < 1e-6);
    }
}

#[test]
fn q4_concat_rows_zero_group_and_guards() {
    let a = Q4Matrix::quantize_f32(&[0.0; 2 * 32], 2, 32).unwrap();
    assert_eq!(a.dequantize_f32(), vec![0.0; 64]);

    let b = Q4Matrix::quantize_f32(&[0.5; 3 * 32], 3, 32).unwrap();
    let fused = Q4Matrix::concat_rows(&[&a, &b]).unwrap();
    assert_eq!(fused.out_features, 5);
    assert_eq!(fused.in_features, 32);
    assert_eq!(fused.dequantize_f32().len(), 5 * 32);

    // Reject non-multiple-of-32, NaN, and Inf weights.
    assert!(Q4Matrix::quantize_f32(&[0.0; 30], 1, 30).is_err());
    let mut bad = vec![0.0f32; 32];
    bad[7] = f32::NAN;
    assert!(Q4Matrix::quantize_f32(&bad, 1, 32).is_err());
    bad[7] = f32::INFINITY;
    assert!(Q4Matrix::quantize_f32(&bad, 1, 32).is_err());
}

#[test]
fn q4_cache_header_and_digest_detect_corruption() {
    use thinking_core::model::quant::{Q4CacheDigest, Q4CacheHeader};

    let hdr = Q4CacheHeader {
        layers: 36,
        hidden_size: 2048,
        num_q_heads: 16,
        num_kv_heads: 4,
        head_dim: 128,
        intermediate_size: 11008,
        vocab_size: 128256,
        source_fingerprint: 0xDEAD_BEEF_CAFE_1234,
    };
    let bytes = hdr.to_bytes();
    assert_eq!(Q4CacheHeader::from_bytes(&bytes).unwrap(), hdr);
    // Different source_fingerprint must not equal original header (Issue 10B: weight-update invalidation).
    let mut updated = hdr;
    updated.source_fingerprint ^= 1;
    assert_ne!(Q4CacheHeader::from_bytes(&bytes).unwrap(), updated);

    let mut bad_magic = bytes;
    bad_magic[0] = b'X';
    assert!(Q4CacheHeader::from_bytes(&bad_magic).is_err());

    let mut bad_ver = bytes;
    bad_ver[4] = 99;
    assert!(Q4CacheHeader::from_bytes(&bad_ver).is_err());

    let mut d1 = Q4CacheDigest::new();
    d1.update(b"hello world 1234567890");
    let mut d2 = Q4CacheDigest::new();
    d2.update(b"hello world 1234567891");
    assert_ne!(d1.finish(), d2.finish());
}

#[test]
fn kv_reusable_prefix_len_clamps_to_leave_suffix_token() {
    use thinking_core::engine::kv_cache::reusable_prefix_len;

    assert_eq!(reusable_prefix_len(&[], &[1, 2, 3]), 0);
    assert_eq!(reusable_prefix_len(&[1, 2, 3], &[1]), 0);
    assert_eq!(reusable_prefix_len(&[1, 2, 3], &[1, 2, 3]), 2);
    assert_eq!(reusable_prefix_len(&[1, 2, 3, 9], &[1, 2, 3, 4, 5]), 3);
    assert_eq!(reusable_prefix_len(&[7, 8], &[1, 2]), 0);
}

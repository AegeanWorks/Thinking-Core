//! Imperative Shell streaming safetensors model directory loader & inspector.
//!
//! Reads HuggingFace `config.json`, `model.safetensors.index.json`, `tokenizer.json`,
//! and random-accesses individual tensors from `.safetensors` shards via `Seek` + `read_exact`
//! without loading entire 4.7 GB shards into RAM.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::backend::Tensor2D;
use crate::model::gated_experts::GatedExpertBank;
use crate::model::loader::{
    decode_tensor_2d, decode_tensor_f32, parse_hf_config_json, parse_safetensors_header,
    parse_safetensors_index_json, parse_safetensors_tensors, SafetensorsTensorInfo,
};
use crate::model::parts::{ThinkingCoreModel, TransformerBlock};
use crate::model::tokenizer::BpeTokenizer;
use crate::types::ModelConfig;

/// Lightweight summary of a local HuggingFace safetensors model directory.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelDirSummary {
    pub dir: PathBuf,
    pub config: ModelConfig,
    pub total_shards: usize,
    pub total_tensors: usize,
    pub total_weight_bytes: u64,
    pub has_tokenizer: bool,
}

/// Open shard header index for fast random-access tensor reads with cached `File` handles.
pub struct ShardIndex {
    dir: PathBuf,
    weight_map: BTreeMap<String, String>,
    /// shard_name -> (data_offset, tensor_name -> SafetensorsTensorInfo)
    headers: HashMap<String, (usize, HashMap<String, SafetensorsTensorInfo>)>,
    open_files: RefCell<HashMap<String, File>>,
}

impl ShardIndex {
    /// Opens and parses `model.safetensors.index.json` (or single `model.safetensors`) + shard headers.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let index_path = dir.join("model.safetensors.index.json");
        let weight_map = if index_path.exists() {
            let txt = fs::read_to_string(&index_path).map_err(|e| {
                format!(
                    "Failed to read {}: {e}. Why: index file unreadable. Fix: check permissions.",
                    index_path.display()
                )
            })?;
            parse_safetensors_index_json(&txt)?
        } else {
            let single = dir.join("model.safetensors");
            if !single.exists() {
                return Err(format!(
                    "No model.safetensors.index.json or model.safetensors in {}.",
                    dir.display()
                ));
            }
            let (_, infos) = read_shard_header(&single)?;
            let mut map = BTreeMap::new();
            for name in infos.keys() {
                map.insert(name.clone(), "model.safetensors".to_string());
            }
            map
        };

        let unique_shards: BTreeSet<&String> = weight_map.values().collect();
        let mut headers = HashMap::with_capacity(unique_shards.len());
        for shard in unique_shards {
            let shard_path = dir.join(shard);
            let parsed = read_shard_header(&shard_path)?;
            headers.insert(shard.clone(), parsed);
        }

        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map,
            headers,
            open_files: RefCell::new(HashMap::new()),
        })
    }

    pub fn tensor_count(&self) -> usize {
        self.weight_map.len()
    }

    pub fn shard_count(&self) -> usize {
        self.headers.len()
    }

    /// Reads the exact raw bytes of one named tensor via `Seek` + `read_exact`.
    pub fn read_tensor_raw(&self, name: &str) -> Result<(SafetensorsTensorInfo, Vec<u8>), String> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| format!("Tensor '{name}' not found in safetensors index."))?;
        let (data_offset, table) = self
            .headers
            .get(shard)
            .ok_or_else(|| format!("Shard '{shard}' header not loaded."))?;
        let info = table
            .get(name)
            .ok_or_else(|| format!("Tensor '{name}' missing from shard '{shard}' header."))?
            .clone();

        let mut files = self.open_files.borrow_mut();
        if !files.contains_key(shard) {
            let shard_path = self.dir.join(shard);
            let f = File::open(&shard_path)
                .map_err(|e| format!("Failed to open shard {}: {e}", shard_path.display()))?;
            files.insert(shard.clone(), f);
        }
        let file = files.get_mut(shard).unwrap();
        let start = (*data_offset as u64)
            .checked_add(info.data_offsets.0 as u64)
            .ok_or_else(|| format!("Offset overflow for tensor '{name}'."))?;
        file.seek(SeekFrom::Start(start))
            .map_err(|e| format!("Failed to seek to tensor '{name}': {e}"))?;
        let mut buf = vec![0u8; info.byte_len()];
        file.read_exact(&mut buf)
            .map_err(|e| format!("Failed to read tensor '{name}' ({} bytes): {e}", buf.len()))?;
        Ok((info, buf))
    }

    /// Reads a 1D tensor (e.g., RMSNorm weight) as `Vec<f32>`.
    pub fn read_tensor_1d_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (info, raw) = self.read_tensor_raw(name)?;
        if info.shape.len() != 1 {
            return Err(format!(
                "Expected 1D tensor for '{name}', got shape {:?}.",
                info.shape
            ));
        }
        decode_tensor_f32(&raw, info.dtype, info.shape[0])
    }

    /// Reads a 2D tensor as `Tensor2D`, optionally transposing `[out, in] -> [in, out]`.
    pub fn read_tensor_2d_f32(&self, name: &str, transpose: bool) -> Result<Tensor2D, String> {
        let (info, raw) = self.read_tensor_raw(name)?;
        decode_tensor_2d(&raw, &info, transpose)
    }
}

fn read_shard_header(
    shard_path: &Path,
) -> Result<(usize, HashMap<String, SafetensorsTensorInfo>), String> {
    let mut file = File::open(shard_path)
        .map_err(|e| format!("Failed to open shard {}: {e}", shard_path.display()))?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| format!("Failed to read header length of {}: {e}", shard_path.display()))?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len > 64 * 1024 * 1024 {
        return Err(format!(
            "Refusing oversized header ({header_len} bytes) in {}.",
            shard_path.display()
        ));
    }
    let mut prefix = vec![0u8; 8 + header_len];
    prefix[..8].copy_from_slice(&len_buf);
    file.read_exact(&mut prefix[8..])
        .map_err(|e| format!("Failed to read header JSON of {}: {e}", shard_path.display()))?;
    let hdr = parse_safetensors_header(&prefix)?;
    let list = parse_safetensors_tensors(&hdr.header_json)?;
    let map = list.into_iter().map(|t| (t.name.clone(), t)).collect();
    Ok((hdr.data_offset, map))
}

/// Reads and parses `config.json` from a local HuggingFace model directory.
pub fn load_config_from_dir(dir: &Path) -> Result<ModelConfig, String> {
    let cfg_path = dir.join("config.json");
    let cfg_str = fs::read_to_string(&cfg_path).map_err(|e| {
        format!(
            "Failed to read {}: {e}. Why: model directory missing config.json. Fix: pass a downloaded HF model directory.",
            cfg_path.display()
        )
    })?;
    let model_id = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model");
    parse_hf_config_json(&cfg_str, model_id)
}

/// Inspects a local model directory (`config.json`, safetensors index/shards, `tokenizer.json`) in <5ms.
pub fn inspect_model_dir(dir: &Path) -> Result<ModelDirSummary, String> {
    let config = load_config_from_dir(dir)?;
    let index = ShardIndex::open(dir)?;

    let unique_shards: BTreeSet<&String> = index.weight_map.values().collect();
    let mut total_weight_bytes = 0u64;
    for shard in unique_shards {
        let meta = fs::metadata(dir.join(shard))
            .map_err(|e| format!("Missing shard {shard}: {e}"))?;
        total_weight_bytes += meta.len();
    }

    Ok(ModelDirSummary {
        dir: dir.to_path_buf(),
        config,
        total_shards: index.shard_count(),
        total_tensors: index.tensor_count(),
        total_weight_bytes,
        has_tokenizer: dir.join("tokenizer.json").exists(),
    })
}

/// Loads `tokenizer.json` from a local model directory into a pure-Rust `BpeTokenizer`.
pub fn load_tokenizer_from_dir(dir: &Path) -> Result<BpeTokenizer, String> {
    let tok_path = dir.join("tokenizer.json");
    let txt = fs::read_to_string(&tok_path)
        .map_err(|e| format!("Failed to read {}: {e}", tok_path.display()))?;
    BpeTokenizer::from_json(&txt)
}

/// Loads a real HuggingFace safetensors model (`SmolLM3-3B` / Llama-3 / Qwen3) into `ThinkingCoreModel`.
///
/// `max_layers`: pass `None` for all layers, or `Some(n)` for fast partial-layer smoke verification.
pub fn load_thinking_core_f32(
    dir: &Path,
    expert_rank: usize,
    initial_slots: usize,
    max_layers: Option<usize>,
) -> Result<ThinkingCoreModel, String> {
    let mut cfg = load_config_from_dir(dir)?;
    if let Some(limit) = max_layers {
        cfg.num_hidden_layers = cfg.num_hidden_layers.min(limit);
    }
    let index = ShardIndex::open(dir)?;

    let embed_tokens = index.read_tensor_2d_f32("model.embed_tokens.weight", false)?;
    let final_norm = index.read_tensor_1d_f32("model.norm.weight")?;
    let lm_head = if cfg.tie_word_embeddings {
        Tensor2D::zeros(0, 0)
    } else {
        index.read_tensor_2d_f32("lm_head.weight", true)?
    };

    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);

    for layer_idx in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{layer_idx}");
        let block = TransformerBlock {
            layer_idx,
            num_q_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
            use_rope: cfg.uses_rope(layer_idx),
            norm1: index.read_tensor_1d_f32(&format!("{p}.input_layernorm.weight"))?,
            norm2: index.read_tensor_1d_f32(&format!("{p}.post_attention_layernorm.weight"))?,
            w_q: index.read_tensor_2d_f32(&format!("{p}.self_attn.q_proj.weight"), true)?,
            w_k: index.read_tensor_2d_f32(&format!("{p}.self_attn.k_proj.weight"), true)?,
            w_v: index.read_tensor_2d_f32(&format!("{p}.self_attn.v_proj.weight"), true)?,
            w_o: index.read_tensor_2d_f32(&format!("{p}.self_attn.o_proj.weight"), true)?,
            w_gate: index.read_tensor_2d_f32(&format!("{p}.mlp.gate_proj.weight"), true)?,
            w_up: index.read_tensor_2d_f32(&format!("{p}.mlp.up_proj.weight"), true)?,
            w_down: index.read_tensor_2d_f32(&format!("{p}.mlp.down_proj.weight"), true)?,
            q_experts: GatedExpertBank::new(d, q_dim, expert_rank, 2, initial_slots),
            o_experts: GatedExpertBank::new(q_dim, d, expert_rank, 2, initial_slots),
            mlp_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
        };
        blocks.push(block);
    }

    let split_layer = cfg.num_hidden_layers / 2;
    Ok(ThinkingCoreModel {
        config: cfg,
        split_layer,
        blocks,
        final_norm,
        embed_tokens: Some(embed_tokens),
        lm_head,
    })
}

/// Streams a BF16 HuggingFace safetensors model directly into AMD RX 9060 XT VRAM (~6.15 GB for SmolLM3-3B).
#[cfg(feature = "rocm")]
pub fn load_gpu_resident_bf16(
    dir: &Path,
    expert_rank: usize,
    initial_slots: usize,
    max_layers: Option<usize>,
) -> Result<crate::backend_rocm::GpuResidentModel, String> {
    use crate::backend_rocm::{DeviceBuf, GpuBf16Matrix, GpuResidentModel, GpuTransformerBlock};
    use crate::model::loader::{decode_tensor_bf16_raw, SafetensorsDType};

    let mut cfg = load_config_from_dir(dir)?;
    if let Some(limit) = max_layers {
        cfg.num_hidden_layers = cfg.num_hidden_layers.min(limit);
    }
    let index = ShardIndex::open(dir)?;

    let load_bf16_raw = |name: &str| -> Result<(Vec<u8>, usize, usize), String> {
        let (info, raw) = index.read_tensor_raw(name)?;
        if info.dtype != SafetensorsDType::BF16 || info.shape.len() != 2 {
            return Err(format!(
                "Expected 2D BF16 tensor for '{name}', got {:?} shape {:?}.",
                info.dtype, info.shape
            ));
        }
        Ok((raw, info.shape[0], info.shape[1]))
    };
    let load_bf16_mat = |name: &str| -> Result<GpuBf16Matrix, String> {
        let (raw, rows, cols) = load_bf16_raw(name)?;
        GpuBf16Matrix::from_bf16_bytes(&raw, rows, cols)
    };

    let (emb_info, emb_raw) = index.read_tensor_raw("model.embed_tokens.weight")?;
    if emb_info.dtype != SafetensorsDType::BF16 || emb_info.shape.len() != 2 {
        return Err(format!(
            "Expected 2D BF16 embed_tokens, got {:?} shape {:?}.",
            emb_info.dtype, emb_info.shape
        ));
    }
    let embed_tokens_bf16_host = decode_tensor_bf16_raw(&emb_raw, &emb_info)?;
    let lm_head_gpu = if cfg.tie_word_embeddings {
        GpuBf16Matrix::from_bf16_bytes(&emb_raw, emb_info.shape[0], emb_info.shape[1])?
    } else {
        load_bf16_mat("lm_head.weight")?
    };
    // Free ~525 MB raw embedding buffer immediately before streaming the 36 transformer blocks.
    drop(emb_raw);
    let final_norm_gpu = DeviceBuf::from_f32_slice(&index.read_tensor_1d_f32("model.norm.weight")?)?;

    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);

    for layer_idx in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{layer_idx}");
        let norm1_gpu =
            DeviceBuf::from_f32_slice(&index.read_tensor_1d_f32(&format!("{p}.input_layernorm.weight"))?)?;
        let norm2_gpu = DeviceBuf::from_f32_slice(
            &index.read_tensor_1d_f32(&format!("{p}.post_attention_layernorm.weight"))?,
        )?;
        let (rq, oq, _) = load_bf16_raw(&format!("{p}.self_attn.q_proj.weight"))?;
        let (rk, ok, _) = load_bf16_raw(&format!("{p}.self_attn.k_proj.weight"))?;
        let (rv, ov, _) = load_bf16_raw(&format!("{p}.self_attn.v_proj.weight"))?;
        let w_qkv = GpuBf16Matrix::from_concat_bf16_bytes(&[(&rq, oq), (&rk, ok), (&rv, ov)], d)?;
        drop((rq, rk, rv));

        let (rg, og, _) = load_bf16_raw(&format!("{p}.mlp.gate_proj.weight"))?;
        let (ru, ou, _) = load_bf16_raw(&format!("{p}.mlp.up_proj.weight"))?;
        let w_gate_up = GpuBf16Matrix::from_concat_bf16_bytes(&[(&rg, og), (&ru, ou)], d)?;
        drop((rg, ru));

        blocks.push(GpuTransformerBlock {
            layer_idx,
            num_q_heads: cfg.num_attention_heads,
            num_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            rope_theta: cfg.rope_theta,
            rms_norm_eps: cfg.rms_norm_eps,
            use_rope: cfg.uses_rope(layer_idx),
            norm1_gpu,
            norm2_gpu,
            w_qkv,
            w_o: load_bf16_mat(&format!("{p}.self_attn.o_proj.weight"))?,
            w_gate_up,
            w_down: load_bf16_mat(&format!("{p}.mlp.down_proj.weight"))?,
            q_experts: GatedExpertBank::new(d, q_dim, expert_rank, 2, initial_slots),
            o_experts: GatedExpertBank::new(q_dim, d, expert_rank, 2, initial_slots),
            mlp_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
        });
    }

    Ok(GpuResidentModel {
        config: cfg,
        blocks,
        final_norm_gpu,
        embed_tokens_bf16_host,
        lm_head_gpu,
    })
}

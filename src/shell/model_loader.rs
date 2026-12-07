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
/// Weight quantization mode for GPU-resident ROCm loading.
#[cfg(feature = "rocm")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuQuantMode {
    Bf16,
    Q4,
}

#[cfg(feature = "rocm")]
pub fn load_gpu_resident_bf16(
    dir: &Path,
    expert_rank: usize,
    initial_slots: usize,
    max_layers: Option<usize>,
) -> Result<crate::backend_rocm::GpuResidentModel, String> {
    load_gpu_resident(dir, expert_rank, initial_slots, max_layers, GpuQuantMode::Bf16)
}

#[cfg(feature = "rocm")]
fn quantize_bf16_parallel(
    raw: &[u8],
    rows: usize,
    cols: usize,
) -> Result<crate::model::quant::Q4Matrix, String> {
    use crate::model::quant::Q4Matrix;

    let n_threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 16);
    if rows < 256 || n_threads <= 1 {
        return Q4Matrix::quantize_bf16_bytes(raw, rows, cols);
    }
    let row_bytes = cols * 2;
    if raw.len() != rows * row_bytes {
        return Q4Matrix::quantize_bf16_bytes(raw, rows, cols);
    }
    let rows_per_chunk = rows.div_ceil(n_threads);
    let mut results: Vec<Result<Q4Matrix, String>> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(n_threads);
        let mut start_row = 0usize;
        while start_row < rows {
            let chunk_rows = (rows - start_row).min(rows_per_chunk);
            let slice = &raw[start_row * row_bytes..(start_row + chunk_rows) * row_bytes];
            handles.push(s.spawn(move || Q4Matrix::quantize_bf16_bytes(slice, chunk_rows, cols)));
            start_row += chunk_rows;
        }
        handles
            .into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| "Q4 parallel quantizer thread panicked.".to_string())?
            })
            .collect()
    });
    let mut parts = Vec::with_capacity(results.len());
    for res in results.drain(..) {
        parts.push(res?);
    }
    let refs: Vec<&Q4Matrix> = parts.iter().collect();
    Q4Matrix::concat_rows(&refs)
}

#[cfg(feature = "rocm")]
static Q4_CACHE_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Computes a deterministic fingerprint over all `.safetensors` shards in `dir`
/// (sorted filename + byte length + mtime nanos) so updated weights automatically
/// invalidate `.thinking-core-q4-v2.tc` even when model geometry is unchanged.
#[cfg(feature = "rocm")]
fn compute_safetensors_fingerprint(dir: &Path) -> u64 {
    let mut entries: Vec<(String, u64, u128)> = Vec::new();
    if let Ok(rd) = fs::read_dir(dir) {
        for entry in rd.flatten() {
            let path = entry.path();
            if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                if let Ok(meta) = entry.metadata() {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let mtime = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                        .map_or(0, |d| d.as_nanos());
                    entries.push((name, meta.len(), mtime));
                }
            }
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));
    let mut d = crate::model::quant::Q4CacheDigest::new();
    for (name, len, mtime) in entries {
        d.update(name.as_bytes());
        d.update(&len.to_le_bytes());
        d.update(&mtime.to_le_bytes());
    }
    d.finish()
}

#[cfg(feature = "rocm")]
fn q4_cache_header_for(dir: &Path, cfg: &ModelConfig) -> crate::model::quant::Q4CacheHeader {
    crate::model::quant::Q4CacheHeader {
        layers: cfg.num_hidden_layers as u32,
        hidden_size: cfg.hidden_size as u32,
        num_q_heads: cfg.num_attention_heads as u32,
        num_kv_heads: cfg.num_key_value_heads as u32,
        head_dim: cfg.head_dim as u32,
        intermediate_size: cfg.intermediate_size as u32,
        vocab_size: cfg.vocab_size as u32,
        source_fingerprint: compute_safetensors_fingerprint(dir),
    }
}

#[cfg(feature = "rocm")]
struct Q4CacheWriter {
    writer: Option<std::io::BufWriter<File>>,
    digest: crate::model::quant::Q4CacheDigest,
    tmp_path: PathBuf,
    final_path: PathBuf,
    committed: bool,
    failed: bool,
}

#[cfg(feature = "rocm")]
impl Q4CacheWriter {
    fn create(dir: &Path, hdr: &crate::model::quant::Q4CacheHeader) -> Option<Self> {
        use std::io::Write;
        let final_path = dir.join(crate::model::quant::Q4_CACHE_FILENAME);
        let seq = Q4_CACHE_TMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp_name = format!(
            "{}.tmp.{}.{}",
            crate::model::quant::Q4_CACHE_FILENAME,
            std::process::id(),
            seq
        );
        let tmp_path = dir.join(tmp_name);
        let file = File::create(&tmp_path).ok()?;
        let mut writer = std::io::BufWriter::with_capacity(4 * 1024 * 1024, file);
        let hdr_bytes = hdr.to_bytes();
        if writer.write_all(&hdr_bytes).is_err() {
            let _ = fs::remove_file(&tmp_path);
            return None;
        }
        let mut digest = crate::model::quant::Q4CacheDigest::new();
        digest.update(&hdr_bytes);
        Some(Self {
            writer: Some(writer),
            digest,
            tmp_path,
            final_path,
            committed: false,
            failed: false,
        })
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        use std::io::Write;
        if self.failed {
            return;
        }
        self.digest.update(bytes);
        if let Some(w) = self.writer.as_mut() {
            if w.write_all(bytes).is_err() {
                self.failed = true;
            }
        }
    }

    fn write_u16_slice(&mut self, data: &[u16]) {
        let mut buf = Vec::with_capacity(data.len() * 2);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(&buf);
    }

    fn write_f32_slice(&mut self, data: &[f32]) {
        let mut buf = Vec::with_capacity(data.len() * 4);
        for &v in data {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_bytes(&buf);
    }

    fn write_q4(&mut self, q: &crate::model::quant::Q4Matrix) {
        self.write_bytes(&q.qdata);
        self.write_u16_slice(&q.scales_bf16);
    }

    fn finish(mut self) {
        use std::io::Write;
        if self.failed {
            return;
        }
        let Some(mut w) = self.writer.take() else {
            return;
        };
        let tag = self.digest.finish().to_le_bytes();
        if w.write_all(&tag).is_err() || w.flush().is_err() {
            return;
        }
        if let Ok(file) = w.into_inner() {
            if file.sync_all().is_ok() {
                drop(file);
                if fs::rename(&self.tmp_path, &self.final_path).is_ok() {
                    self.committed = true;
                }
            }
        }
    }
}

#[cfg(feature = "rocm")]
impl Drop for Q4CacheWriter {
    fn drop(&mut self) {
        if !self.committed {
            let _ = fs::remove_file(&self.tmp_path);
        }
    }
}

#[cfg(feature = "rocm")]
fn try_load_gpu_q4_from_cache(
    dir: &Path,
    cfg: &ModelConfig,
    expected_hdr: &crate::model::quant::Q4CacheHeader,
    expert_rank: usize,
    initial_slots: usize,
) -> Result<crate::backend_rocm::GpuResidentModel, String> {
    use crate::backend_rocm::{
        DeviceBuf, GpuQ4Matrix, GpuResidentModel, GpuTransformerBlock,
    };
    use crate::model::quant::{
        Q4CacheDigest, Q4CacheHeader, Q4Matrix, Q4_CACHE_FILENAME, Q4_CACHE_HEADER_BYTES,
        Q4_GROUP_SIZE,
    };

    let cache_path = dir.join(Q4_CACHE_FILENAME);
    let file = File::open(&cache_path).map_err(|e| format!("open Q4 cache: {e}"))?;
    let mut reader = std::io::BufReader::with_capacity(4 * 1024 * 1024, file);
    let mut digest = Q4CacheDigest::new();

    let mut hdr_bytes = [0u8; Q4_CACHE_HEADER_BYTES];
    reader
        .read_exact(&mut hdr_bytes)
        .map_err(|e| format!("read Q4 cache header: {e}"))?;
    let hdr = Q4CacheHeader::from_bytes(&hdr_bytes)?;
    if hdr != *expected_hdr {
        return Err("Q4 cache header mismatch.".to_string());
    }
    digest.update(&hdr_bytes);

    let read_exact_hashed =
        |r: &mut std::io::BufReader<File>, d: &mut Q4CacheDigest, len: usize| -> Result<Vec<u8>, String> {
            let mut buf = vec![0u8; len];
            r.read_exact(&mut buf)
                .map_err(|e| format!("Q4 cache truncated: {e}"))?;
            d.update(&buf);
            Ok(buf)
        };
    let read_u16_vec =
        |r: &mut std::io::BufReader<File>, d: &mut Q4CacheDigest, count: usize| -> Result<Vec<u16>, String> {
            let mut out = vec![0u16; count];
            let byte_slice = unsafe {
                std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 2)
            };
            r.read_exact(byte_slice)
                .map_err(|e| format!("Q4 cache truncated: {e}"))?;
            d.update(byte_slice);
            #[cfg(target_endian = "big")]
            for v in &mut out {
                *v = u16::from_le(*v);
            }
            Ok(out)
        };
    let read_f32_vec =
        |r: &mut std::io::BufReader<File>, d: &mut Q4CacheDigest, count: usize| -> Result<Vec<f32>, String> {
            #[cfg(target_endian = "big")]
            {
                let mut raw = vec![0u32; count];
                let byte_slice = unsafe {
                    std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), count * 4)
                };
                r.read_exact(byte_slice)
                    .map_err(|e| format!("Q4 cache truncated: {e}"))?;
                d.update(byte_slice);
                return Ok(raw
                    .into_iter()
                    .map(|v| f32::from_bits(u32::from_le(v)))
                    .collect());
            }
            #[cfg(not(target_endian = "big"))]
            {
                let mut out = vec![0.0f32; count];
                let byte_slice = unsafe {
                    std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), count * 4)
                };
                r.read_exact(byte_slice)
                    .map_err(|e| format!("Q4 cache truncated: {e}"))?;
                d.update(byte_slice);
                Ok(out)
            }
        };
    let read_gpu_q4 = |r: &mut std::io::BufReader<File>,
                       d: &mut Q4CacheDigest,
                       out_f: usize,
                       in_f: usize|
     -> Result<GpuQ4Matrix, String> {
        let qdata = read_exact_hashed(r, d, out_f * (in_f / 2))?;
        let scales_bf16 = read_u16_vec(r, d, out_f * (in_f / Q4_GROUP_SIZE))?;
        let q = Q4Matrix {
            out_features: out_f,
            in_features: in_f,
            qdata,
            scales_bf16,
        };
        GpuQ4Matrix::from_q4_matrix(&q)
    };

    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;

    let embed_tokens_bf16_host = read_u16_vec(&mut reader, &mut digest, cfg.vocab_size * d)?;
    let lm_head_gpu = read_gpu_q4(&mut reader, &mut digest, cfg.vocab_size, d)?.into();
    let final_norm = read_f32_vec(&mut reader, &mut digest, d)?;
    let final_norm_gpu = DeviceBuf::from_f32_slice(&final_norm)?;

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    for layer_idx in 0..cfg.num_hidden_layers {
        let norm1 = read_f32_vec(&mut reader, &mut digest, d)?;
        let norm2 = read_f32_vec(&mut reader, &mut digest, d)?;
        let norm1_gpu = DeviceBuf::from_f32_slice(&norm1)?;
        let norm2_gpu = DeviceBuf::from_f32_slice(&norm2)?;
        let w_qkv = read_gpu_q4(&mut reader, &mut digest, q_dim + 2 * kv_dim, d)?.into();
        let w_gate_up = read_gpu_q4(&mut reader, &mut digest, 2 * inter, d)?.into();
        let w_o = read_gpu_q4(&mut reader, &mut digest, d, q_dim)?.into();
        let w_down = read_gpu_q4(&mut reader, &mut digest, d, inter)?.into();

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
            w_o,
            w_gate_up,
            w_down,
            q_experts: GatedExpertBank::new(d, q_dim, expert_rank, 2, initial_slots),
            o_experts: GatedExpertBank::new(q_dim, d, expert_rank, 2, initial_slots),
            mlp_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
            gpu_experts: Default::default(),
        });
    }

    let mut tag_bytes = [0u8; 8];
    reader
        .read_exact(&mut tag_bytes)
        .map_err(|e| format!("Q4 cache missing checksum: {e}"))?;
    let expected_tag = u64::from_le_bytes(tag_bytes);
    if digest.finish() != expected_tag {
        return Err("Q4 cache checksum mismatch (corrupt file).".to_string());
    }

    Ok(GpuResidentModel {
        config: cfg.clone(),
        blocks,
        final_norm_gpu,
        embed_tokens_bf16_host,
        lm_head_gpu,
    })
}

#[cfg(feature = "rocm")]
pub fn load_gpu_resident(
    dir: &Path,
    expert_rank: usize,
    initial_slots: usize,
    max_layers: Option<usize>,
    quant: GpuQuantMode,
) -> Result<crate::backend_rocm::GpuResidentModel, String> {
    use crate::backend_rocm::{
        DeviceBuf, GpuBf16Matrix, GpuLinearWeight, GpuQ4Matrix, GpuResidentModel,
        GpuTransformerBlock,
    };
    use crate::model::loader::{decode_tensor_bf16_raw, SafetensorsDType};
    use crate::model::quant::Q4Matrix;

    let mut cfg = load_config_from_dir(dir)?;
    if let Some(limit) = max_layers {
        cfg.num_hidden_layers = cfg.num_hidden_layers.min(limit);
    }

    let expected_hdr = q4_cache_header_for(dir, &cfg);
    if quant == GpuQuantMode::Q4 && max_layers.is_none() {
        if let Ok(cached) =
            try_load_gpu_q4_from_cache(dir, &cfg, &expected_hdr, expert_rank, initial_slots)
        {
            return Ok(cached);
        }
    }

    let mut cache_writer = if quant == GpuQuantMode::Q4 && max_layers.is_none() {
        Q4CacheWriter::create(dir, &expected_hdr)
    } else {
        None
    };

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
    let upload_weight = |raw: &[u8],
                         rows: usize,
                         cols: usize,
                         cw: &mut Option<Q4CacheWriter>|
     -> Result<GpuLinearWeight, String> {
        match quant {
            GpuQuantMode::Bf16 => Ok(GpuBf16Matrix::from_bf16_bytes(raw, rows, cols)?.into()),
            GpuQuantMode::Q4 => {
                let q = quantize_bf16_parallel(raw, rows, cols)?;
                if let Some(w) = cw.as_mut() {
                    w.write_q4(&q);
                }
                Ok(GpuQ4Matrix::from_q4_matrix(&q)?.into())
            }
        }
    };
    let upload_concat = |parts: &[(&[u8], usize)],
                         cols: usize,
                         cw: &mut Option<Q4CacheWriter>|
     -> Result<GpuLinearWeight, String> {
        match quant {
            GpuQuantMode::Bf16 => Ok(GpuBf16Matrix::from_concat_bf16_bytes(parts, cols)?.into()),
            GpuQuantMode::Q4 => {
                let mut q_parts = Vec::with_capacity(parts.len());
                for &(raw, rows) in parts {
                    q_parts.push(quantize_bf16_parallel(raw, rows, cols)?);
                }
                let refs: Vec<&Q4Matrix> = q_parts.iter().collect();
                let fused = Q4Matrix::concat_rows(&refs)?;
                if let Some(w) = cw.as_mut() {
                    w.write_q4(&fused);
                }
                Ok(GpuQ4Matrix::from_q4_matrix(&fused)?.into())
            }
        }
    };
    let load_weight = |name: &str, cw: &mut Option<Q4CacheWriter>| -> Result<GpuLinearWeight, String> {
        let (raw, rows, cols) = load_bf16_raw(name)?;
        upload_weight(&raw, rows, cols, cw)
    };

    let (emb_info, emb_raw) = index.read_tensor_raw("model.embed_tokens.weight")?;
    if emb_info.dtype != SafetensorsDType::BF16 || emb_info.shape.len() != 2 {
        return Err(format!(
            "Expected 2D BF16 embed_tokens, got {:?} shape {:?}.",
            emb_info.dtype, emb_info.shape
        ));
    }
    let embed_tokens_bf16_host = decode_tensor_bf16_raw(&emb_raw, &emb_info)?;
    if let Some(w) = cache_writer.as_mut() {
        w.write_u16_slice(&embed_tokens_bf16_host);
    }
    let lm_head_gpu = if cfg.tie_word_embeddings {
        upload_weight(&emb_raw, emb_info.shape[0], emb_info.shape[1], &mut cache_writer)?
    } else {
        load_weight("lm_head.weight", &mut cache_writer)?
    };
    // Free ~525 MB raw embedding buffer immediately before streaming the 36 transformer blocks.
    drop(emb_raw);
    let final_norm = index.read_tensor_1d_f32("model.norm.weight")?;
    if let Some(w) = cache_writer.as_mut() {
        w.write_f32_slice(&final_norm);
    }
    let final_norm_gpu = DeviceBuf::from_f32_slice(&final_norm)?;

    let d = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);

    for layer_idx in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{layer_idx}");
        let norm1 = index.read_tensor_1d_f32(&format!("{p}.input_layernorm.weight"))?;
        let norm2 = index.read_tensor_1d_f32(&format!("{p}.post_attention_layernorm.weight"))?;
        if let Some(w) = cache_writer.as_mut() {
            w.write_f32_slice(&norm1);
            w.write_f32_slice(&norm2);
        }
        let norm1_gpu = DeviceBuf::from_f32_slice(&norm1)?;
        let norm2_gpu = DeviceBuf::from_f32_slice(&norm2)?;

        let (rq, oq, _) = load_bf16_raw(&format!("{p}.self_attn.q_proj.weight"))?;
        let (rk, ok, _) = load_bf16_raw(&format!("{p}.self_attn.k_proj.weight"))?;
        let (rv, ov, _) = load_bf16_raw(&format!("{p}.self_attn.v_proj.weight"))?;
        let w_qkv = upload_concat(&[(&rq, oq), (&rk, ok), (&rv, ov)], d, &mut cache_writer)?;
        drop((rq, rk, rv));

        let (rg, og, _) = load_bf16_raw(&format!("{p}.mlp.gate_proj.weight"))?;
        let (ru, ou, _) = load_bf16_raw(&format!("{p}.mlp.up_proj.weight"))?;
        let w_gate_up = upload_concat(&[(&rg, og), (&ru, ou)], d, &mut cache_writer)?;
        drop((rg, ru));

        let w_o = load_weight(&format!("{p}.self_attn.o_proj.weight"), &mut cache_writer)?;
        let w_down = load_weight(&format!("{p}.mlp.down_proj.weight"), &mut cache_writer)?;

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
            w_o,
            w_gate_up,
            w_down,
            q_experts: GatedExpertBank::new(d, q_dim, expert_rank, 2, initial_slots),
            o_experts: GatedExpertBank::new(q_dim, d, expert_rank, 2, initial_slots),
            mlp_experts: GatedExpertBank::new(d, d, expert_rank, 2, initial_slots),
            gpu_experts: Default::default(),
        });
    }

    if let Some(w) = cache_writer {
        w.finish();
    }

    Ok(GpuResidentModel {
        config: cfg,
        blocks,
        final_norm_gpu,
        embed_tokens_bf16_host,
        lm_head_gpu,
    })
}

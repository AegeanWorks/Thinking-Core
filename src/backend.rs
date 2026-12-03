//! Razor-thin TensorBackend abstraction.
//!
//! Default builds use the zero-dependency pure-Rust `CpuBackend` so `cargo test`
//! and `aikit check` compile in <1.5s and execute in <100ms on both Windows and
//! WSL2. Live AMD RX 9060 XT 16 GB execution enables `--features rocm` to bind
//! C++ `libtorch` ROCm 7.2+ (`tch-rs`).

/// Dense row-major 2D tensor `[rows, cols]` used across CPU unit tests and
/// portable model-part composition.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Tensor2D {
    /// Creates a new tensor, validating exact element count.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self, String> {
        let expected = rows.saturating_mul(cols);
        if data.len() != expected {
            return Err(format!(
                "Tensor2D shape mismatch: expected {} elements for [{}x{}], got {}",
                expected,
                rows,
                cols,
                data.len()
            ));
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates a zero-initialized `[rows, cols]` tensor.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    /// Creates a deterministic pseudo-random tensor (xorshift64) for reproducible tests.
    pub fn seeded(rows: usize, cols: usize, seed: u64, scale: f32) -> Self {
        let mut state = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let unit = ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            data.push(unit * scale);
        }
        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f32) {
        self.data[r * self.cols + c] = val;
    }

    /// Transposes `[rows, cols]` into `[cols, rows]`.
    pub fn transpose(&self) -> Self {
        let mut out = vec![0.0; self.data.len()];
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data: out,
        }
    }

    /// Maximum absolute elementwise difference between two same-shaped tensors.
    pub fn max_abs_diff(&self, other: &Self) -> Result<f32, String> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(format!(
                "max_abs_diff shape mismatch: [{}x{}] vs [{}x{}]",
                self.rows, self.cols, other.rows, other.cols
            ));
        }
        let mut max_d = 0.0f32;
        for (a, b) in self.data.iter().zip(other.data.iter()) {
            let d = (a - b).abs();
            if d > max_d {
                max_d = d;
            }
        }
        Ok(max_d)
    }
}

/// Core tensor algebra contract shared by CPU tests and the ROCm GPU backend.
pub trait TensorBackend {
    fn name(&self) -> &'static str;
    fn matmul(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String>;
    fn add(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String>;
    fn scale(&self, a: &Tensor2D, factor: f32) -> Tensor2D;
    fn rms_norm(&self, x: &Tensor2D, weight: &[f32], eps: f32) -> Result<Tensor2D, String>;
    fn silu(&self, x: &Tensor2D) -> Tensor2D;
    fn softmax_rows(&self, x: &Tensor2D) -> Tensor2D;
    fn log_softmax_rows(&self, x: &Tensor2D) -> Tensor2D;
    /// Exact single-head scaled dot-product attention (`q`: `[Tq, D]`, `k`/`v`: `[Tk, D]`).
    fn sdpa(
        &self,
        q: &Tensor2D,
        k: &Tensor2D,
        v: &Tensor2D,
        causal_offset: Option<usize>,
    ) -> Result<Tensor2D, String>;
    /// Zero-copy Split-KV online-softmax (LSE) attention across a read-only
    /// prefix `(k_pre, v_pre)` and a small suffix `(k_suf, v_suf)` with zero concatenation.
    fn split_kv_lse(
        &self,
        q: &Tensor2D,
        k_pre: &Tensor2D,
        v_pre: &Tensor2D,
        k_suf: &Tensor2D,
        v_suf: &Tensor2D,
        causal_suffix: bool,
    ) -> Result<Tensor2D, String>;
}

/// Fast zero-dependency deterministic CPU backend for unit/integration tests.
#[derive(Debug, Default, Clone, Copy)]
pub struct CpuBackend;

impl CpuBackend {
    fn sdpa_with_lse(
        q: &Tensor2D,
        k: &Tensor2D,
        v: &Tensor2D,
        causal_offset: Option<usize>,
    ) -> Result<(Tensor2D, Vec<f32>), String> {
        if q.cols != k.cols || k.rows != v.rows {
            return Err(format!(
                "sdpa shape mismatch: q=[{}x{}], k=[{}x{}], v=[{}x{}]",
                q.rows, q.cols, k.rows, k.cols, v.rows, v.cols
            ));
        }
        let d = q.cols;
        let dv = v.cols;
        let inv_sqrt_d = 1.0 / (d as f32).sqrt();
        let mut out = Tensor2D::zeros(q.rows, dv);
        let mut lse = vec![f32::NEG_INFINITY; q.rows];

        for (i, lse_slot) in lse.iter_mut().enumerate().take(q.rows) {
            let max_j = match causal_offset {
                Some(off) => (off + i + 1).min(k.rows),
                None => k.rows,
            };
            if max_j == 0 {
                continue;
            }
            let mut row_max = f32::NEG_INFINITY;
            let mut scores = Vec::with_capacity(max_j);
            for j in 0..max_j {
                let mut dot = 0.0f32;
                for m in 0..d {
                    dot += q.get(i, m) * k.get(j, m);
                }
                let s = dot * inv_sqrt_d;
                if s > row_max {
                    row_max = s;
                }
                scores.push(s);
            }
            let mut sum_exp = 0.0f32;
            for s in &mut scores {
                *s = (*s - row_max).exp();
                sum_exp += *s;
            }
            *lse_slot = row_max + sum_exp.ln();
            let inv_sum = 1.0 / sum_exp;
            for (j, w) in scores.iter().enumerate() {
                let p = *w * inv_sum;
                for c in 0..dv {
                    let cur = out.get(i, c);
                    out.set(i, c, cur + p * v.get(j, c));
                }
            }
        }
        Ok((out, lse))
    }
}

impl TensorBackend for CpuBackend {
    fn name(&self) -> &'static str {
        "cpu-pure-rust"
    }

    fn matmul(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String> {
        if a.cols != b.rows {
            return Err(format!(
                "matmul shape mismatch: [{}x{}] * [{}x{}]",
                a.rows, a.cols, b.rows, b.cols
            ));
        }
        let mut out = Tensor2D::zeros(a.rows, b.cols);
        for i in 0..a.rows {
            for k in 0..a.cols {
                let aik = a.get(i, k);
                if aik == 0.0 {
                    continue;
                }
                let b_row = k * b.cols;
                let o_row = i * b.cols;
                for j in 0..b.cols {
                    out.data[o_row + j] += aik * b.data[b_row + j];
                }
            }
        }
        Ok(out)
    }

    fn add(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String> {
        if a.rows != b.rows || a.cols != b.cols {
            return Err(format!(
                "add shape mismatch: [{}x{}] + [{}x{}]",
                a.rows, a.cols, b.rows, b.cols
            ));
        }
        let data = a
            .data
            .iter()
            .zip(b.data.iter())
            .map(|(x, y)| x + y)
            .collect();
        Ok(Tensor2D {
            rows: a.rows,
            cols: a.cols,
            data,
        })
    }

    fn scale(&self, a: &Tensor2D, factor: f32) -> Tensor2D {
        Tensor2D {
            rows: a.rows,
            cols: a.cols,
            data: a.data.iter().map(|x| x * factor).collect(),
        }
    }

    fn rms_norm(&self, x: &Tensor2D, weight: &[f32], eps: f32) -> Result<Tensor2D, String> {
        if weight.len() != x.cols {
            return Err(format!(
                "rms_norm weight length {} != cols {}",
                weight.len(),
                x.cols
            ));
        }
        let mut out = Tensor2D::zeros(x.rows, x.cols);
        for r in 0..x.rows {
            let mut sum_sq = 0.0f32;
            for c in 0..x.cols {
                let v = x.get(r, c);
                sum_sq += v * v;
            }
            let inv_rms = 1.0 / (sum_sq / (x.cols as f32) + eps).sqrt();
            for (c, w) in weight.iter().enumerate() {
                out.set(r, c, x.get(r, c) * inv_rms * *w);
            }
        }
        Ok(out)
    }

    fn silu(&self, x: &Tensor2D) -> Tensor2D {
        Tensor2D {
            rows: x.rows,
            cols: x.cols,
            data: x.data.iter().map(|&v| v / (1.0 + (-v).exp())).collect(),
        }
    }

    fn softmax_rows(&self, x: &Tensor2D) -> Tensor2D {
        let mut out = Tensor2D::zeros(x.rows, x.cols);
        for r in 0..x.rows {
            let mut max_v = f32::NEG_INFINITY;
            for c in 0..x.cols {
                max_v = max_v.max(x.get(r, c));
            }
            let mut sum = 0.0f32;
            for c in 0..x.cols {
                let e = (x.get(r, c) - max_v).exp();
                out.set(r, c, e);
                sum += e;
            }
            let inv = 1.0 / sum;
            for c in 0..x.cols {
                out.set(r, c, out.get(r, c) * inv);
            }
        }
        out
    }

    fn log_softmax_rows(&self, x: &Tensor2D) -> Tensor2D {
        let mut out = Tensor2D::zeros(x.rows, x.cols);
        for r in 0..x.rows {
            let mut max_v = f32::NEG_INFINITY;
            for c in 0..x.cols {
                max_v = max_v.max(x.get(r, c));
            }
            let mut sum = 0.0f32;
            for c in 0..x.cols {
                sum += (x.get(r, c) - max_v).exp();
            }
            let lse = max_v + sum.ln();
            for c in 0..x.cols {
                out.set(r, c, x.get(r, c) - lse);
            }
        }
        out
    }

    fn sdpa(
        &self,
        q: &Tensor2D,
        k: &Tensor2D,
        v: &Tensor2D,
        causal_offset: Option<usize>,
    ) -> Result<Tensor2D, String> {
        let (out, _) = Self::sdpa_with_lse(q, k, v, causal_offset)?;
        Ok(out)
    }

    fn split_kv_lse(
        &self,
        q: &Tensor2D,
        k_pre: &Tensor2D,
        v_pre: &Tensor2D,
        k_suf: &Tensor2D,
        v_suf: &Tensor2D,
        causal_suffix: bool,
    ) -> Result<Tensor2D, String> {
        if v_pre.cols != v_suf.cols {
            return Err("split_kv_lse value dimension mismatch".to_string());
        }
        let (o_pre, lse_pre) = Self::sdpa_with_lse(q, k_pre, v_pre, None)?;
        let suf_causal = if causal_suffix { Some(0) } else { None };
        let (o_suf, lse_suf) = Self::sdpa_with_lse(q, k_suf, v_suf, suf_causal)?;

        let mut out = Tensor2D::zeros(q.rows, v_pre.cols);
        for i in 0..q.rows {
            let m = lse_pre[i].max(lse_suf[i]);
            let w_pre = (lse_pre[i] - m).exp();
            let w_suf = (lse_suf[i] - m).exp();
            let inv = 1.0 / (w_pre + w_suf);
            for c in 0..v_pre.cols {
                out.set(i, c, (o_pre.get(i, c) * w_pre + o_suf.get(i, c) * w_suf) * inv);
            }
        }
        Ok(out)
    }
}

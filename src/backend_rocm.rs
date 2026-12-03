//! Direct Rust FFI GPU backend for AMD ROCm 7.2+ (`libamdhip64` + `librocblas` + fused `gfx1200` HIP kernels).
//!
//! Enabled strictly via `--features rocm` (WSL2 Ubuntu 24.04 + `librocdxg` or
//! native Linux ROCm). Features:
//! - Persistent VRAM BF16 weights with fused `W_qkv` & `W_gate_up` projections (`rocblas_gemm_ex`).
//! - Fused `gfx1200` HIP kernels (`RMSNorm->BF16`, `SplitQKV+RoPE+KVAppend`, `GQA-SDPA->BF16`, `SwiGLU->BF16`, `Argmax`).
//! - Static HIP Graph `M=1` decode capture (`hipStreamBeginCapture` / `hipGraphLaunch`) collapsing
//!   all 36 layers + LM head + argmax into ONE single GPU submission per token!

use crate::backend::{CpuBackend, Tensor2D, TensorBackend};
use crate::model::gated_experts::GatedExpertBank;
use crate::model::loader::{bf16_to_f32, f32_to_bf16};
use crate::model::quant::Q4Matrix;
use crate::types::ModelConfig;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

static WORKSPACE_GEN_SEQ: AtomicU64 = AtomicU64::new(1);

type HipError = c_int;
type RocblasStatus = c_int;
type RocblasHandle = *mut c_void;
type HipStream = *mut c_void;
type HipGraph = *mut c_void;
type HipGraphExec = *mut c_void;

const HIP_SUCCESS: HipError = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;

const ROCBLAS_STATUS_SUCCESS: RocblasStatus = 0;
const ROCBLAS_OPERATION_NONE: c_int = 111;
const ROCBLAS_OPERATION_TRANSPOSE: c_int = 112;
const ROCBLAS_DATATYPE_F32_R: c_int = 151;
const ROCBLAS_DATATYPE_BF16_R: c_int = 168;
const ROCBLAS_GEMM_ALGO_STANDARD: c_int = 0;

extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> HipError;
    fn hipDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> HipError;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipError;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> HipError;
    fn hipFree(ptr: *mut c_void) -> HipError;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size_bytes: usize, kind: c_int) -> HipError;
    fn hipDeviceSynchronize() -> HipError;
    fn hipGetErrorString(error: HipError) -> *const c_char;

    fn hipStreamCreate(stream: *mut HipStream) -> HipError;
    fn hipStreamDestroy(stream: HipStream) -> HipError;
    fn hipStreamSynchronize(stream: HipStream) -> HipError;
    fn hipStreamBeginCapture(stream: HipStream, mode: c_int) -> HipError;
    fn hipStreamEndCapture(stream: HipStream, graph: *mut HipGraph) -> HipError;
    fn hipGraphInstantiateWithFlags(
        graph_exec: *mut HipGraphExec,
        graph: HipGraph,
        flags: u64,
    ) -> HipError;
    fn hipGraphDestroy(graph: HipGraph) -> HipError;
    fn hipGraphLaunch(graph_exec: HipGraphExec, stream: HipStream) -> HipError;
    fn hipGraphExecDestroy(graph_exec: HipGraphExec) -> HipError;

    fn rocblas_create_handle(handle: *mut RocblasHandle) -> RocblasStatus;
    fn rocblas_destroy_handle(handle: RocblasHandle) -> RocblasStatus;
    fn rocblas_set_stream(handle: RocblasHandle, stream: HipStream) -> RocblasStatus;
    fn rocblas_sgemm(
        handle: RocblasHandle,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
    ) -> RocblasStatus;
    fn rocblas_gemm_ex(
        handle: RocblasHandle,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        beta: *const c_void,
        c: *const c_void,
        c_type: c_int,
        ldc: c_int,
        d: *mut c_void,
        d_type: c_int,
        ldd: c_int,
        compute_type: c_int,
        algo: c_int,
        solution_index: i32,
        flags: u32,
    ) -> RocblasStatus;

    // Fused stream-aware RDNA 4 (gfx1200) HIP kernels from `kernels/thinking_kernels.hip`.
    fn tc_rms_norm_f32_to_bf16(
        x: *const f32,
        w: *const f32,
        out_bf16: *mut u16,
        rows: c_int,
        d: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_split_qkv_rope_kv_append(
        qkv: *const f32,
        q_out: *mut f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        rows: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        host_start_pos: c_int,
        d_pos_len: *const i32,
        use_rope: c_int,
        theta: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_gqa_sdpa_f32_to_bf16(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out_bf16: *mut u16,
        q_rows: c_int,
        host_kv_len: c_int,
        host_start_pos: c_int,
        d_pos_len: *const i32,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_add_residual_f32(
        x: *mut f32,
        delta: *const f32,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_swiglu_fused_bf16(
        gate_up: *const f32,
        out_bf16: *mut u16,
        rows: c_int,
        inter: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_swiglu_bf16(
        gate: *const f32,
        up: *const f32,
        out_bf16: *mut u16,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_argmax_f32(
        logits: *const f32,
        n: c_int,
        out_idx: *mut u32,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_q4_gemm_bf16_in_f32_out(
        a_bf16: *const u16,
        qdata: *const u8,
        scales_bf16: *const u16,
        c_f32: *mut f32,
        rows: c_int,
        out_features: c_int,
        in_features: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_dequant_q4_to_bf16(
        qdata: *const u8,
        scales_bf16: *const u16,
        out_bf16: *mut u16,
        out_features: c_int,
        in_features: c_int,
        stream: *mut c_void,
    ) -> HipError;
}

fn check_hip(code: HipError, op: &str) -> Result<(), String> {
    if code == HIP_SUCCESS {
        return Ok(());
    }
    let msg = unsafe {
        let ptr = hipGetErrorString(code);
        if ptr.is_null() {
            "unknown hip error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    };
    Err(format!(
        "{op} failed (hipError={code}: {msg}). Why: ROCm runtime or GPU allocation error. Fix: Verify HSA_ENABLE_DXG_DETECTION=1 and rocminfo."
    ))
}

fn check_rocblas(code: RocblasStatus, op: &str) -> Result<(), String> {
    if code == ROCBLAS_STATUS_SUCCESS {
        return Ok(());
    }
    Err(format!(
        "{op} failed (rocblas_status={code}). Why: rocBLAS kernel dispatch failed on GPU. Fix: Check VRAM availability and gfx1200 ROCm 7.2+ runtime."
    ))
}

/// Hardware summary of the active ROCm GPU (device 0).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RocmDeviceInfo {
    pub device_id: i32,
    pub name: String,
    pub free_vram_bytes: usize,
    pub total_vram_bytes: usize,
}

/// Queries live ROCm GPU device 0 name and VRAM capacity via HIP.
pub fn rocm_device_info() -> Result<RocmDeviceInfo, String> {
    let mut count: c_int = 0;
    check_hip(unsafe { hipGetDeviceCount(&mut count) }, "hipGetDeviceCount")?;
    if count <= 0 {
        return Err(
            "No ROCm GPU detected (count=0). Why: /dev/dxg or librocdxg not active. Fix: Export HSA_ENABLE_DXG_DETECTION=1 and verify rocminfo."
                .to_string(),
        );
    }

    let mut name_buf = [0 as c_char; 256];
    check_hip(
        unsafe { hipDeviceGetName(name_buf.as_mut_ptr(), name_buf.len() as c_int, 0) },
        "hipDeviceGetName",
    )?;
    let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }
        .to_string_lossy()
        .trim()
        .to_string();

    let mut free_vram_bytes: usize = 0;
    let mut total_vram_bytes: usize = 0;
    check_hip(
        unsafe { hipMemGetInfo(&mut free_vram_bytes, &mut total_vram_bytes) },
        "hipMemGetInfo",
    )?;

    Ok(RocmDeviceInfo {
        device_id: 0,
        name,
        free_vram_bytes,
        total_vram_bytes,
    })
}

/// RAII wrapper for a device VRAM allocation (`hipMalloc` / `hipFree`).
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

impl DeviceBuf {
    pub fn alloc_bytes(bytes: usize) -> Result<Self, String> {
        let alloc_size = bytes.max(4);
        let mut ptr: *mut c_void = ptr::null_mut();
        check_hip(unsafe { hipMalloc(&mut ptr, alloc_size) }, "hipMalloc")?;
        Ok(Self {
            ptr,
            bytes: alloc_size,
        })
    }

    pub fn from_raw_bytes(data: &[u8]) -> Result<Self, String> {
        let buf = Self::alloc_bytes(data.len())?;
        if !data.is_empty() {
            check_hip(
                unsafe {
                    hipMemcpy(
                        buf.ptr,
                        data.as_ptr().cast::<c_void>(),
                        data.len(),
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy(H2D raw)",
            )?;
        }
        Ok(buf)
    }

    pub fn from_f32_slice(data: &[f32]) -> Result<Self, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc_bytes(bytes)?;
        buf.upload_f32_slice(data)?;
        Ok(buf)
    }

    pub fn upload_f32_slice(&self, data: &[f32]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf f32 upload overflow: requested {bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpy(
                        self.ptr,
                        data.as_ptr().cast::<c_void>(),
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy(H2D f32)",
            )?;
        }
        Ok(())
    }

    pub fn upload_i32_slice(&self, data: &[i32]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf i32 upload overflow: requested {bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpy(
                        self.ptr,
                        data.as_ptr().cast::<c_void>(),
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy(H2D i32)",
            )?;
        }
        Ok(())
    }

    pub fn upload_u16_slice(&self, data: &[u16]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf bf16 upload overflow: requested {bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpy(
                        self.ptr,
                        data.as_ptr().cast::<c_void>(),
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy(H2D bf16)",
            )?;
        }
        Ok(())
    }

    pub fn copy_to_f32_slice(&self, out: &mut [f32]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf f32 copy overflow: requested {bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpy(
                        out.as_mut_ptr().cast::<c_void>(),
                        self.ptr as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "hipMemcpy(D2H f32)",
            )?;
        }
        Ok(())
    }

    pub fn copy_to_u16_slice(&self, out: &mut [u16]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf bf16 copy overflow: requested {bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpy(
                        out.as_mut_ptr().cast::<c_void>(),
                        self.ptr as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "hipMemcpy(D2H bf16)",
            )?;
        }
        Ok(())
    }

    pub fn copy_to_u32_scalar(&self) -> Result<u32, String> {
        let mut val: u32 = 0;
        check_hip(
            unsafe {
                hipMemcpy(
                    (&mut val as *mut u32).cast::<c_void>(),
                    self.ptr as *const c_void,
                    std::mem::size_of::<u32>(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            },
            "hipMemcpy(D2H u32)",
        )?;
        Ok(val)
    }

    pub fn vram_bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            let _ = unsafe { hipFree(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Persistent GPU-resident BF16 weight matrix stored in HuggingFace row-major
/// `[out_features, in_features]` layout — zero transpose, uploaded once to VRAM.
pub struct GpuBf16Matrix {
    buf: DeviceBuf,
    pub out_features: usize,
    pub in_features: usize,
}

impl GpuBf16Matrix {
    /// Uploads raw little-endian BF16 safetensors bytes directly into GPU VRAM.
    pub fn from_bf16_bytes(
        raw: &[u8],
        out_features: usize,
        in_features: usize,
    ) -> Result<Self, String> {
        let expected = out_features
            .checked_mul(in_features)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "GpuBf16Matrix size overflow.".to_string())?;
        if raw.len() != expected {
            return Err(format!(
                "GpuBf16Matrix byte length mismatch: expected {expected} for [{out_features}x{in_features}] BF16, got {}.",
                raw.len()
            ));
        }
        let buf = DeviceBuf::from_raw_bytes(raw)?;
        Ok(Self {
            buf,
            out_features,
            in_features,
        })
    }

    /// Concatenates multiple row-major `[out_i, in_features]` BF16 weight slices vertically
    /// into one contiguous GPU-resident BF16 matrix (`[sum(out_i), in_features]`).
    pub fn from_concat_bf16_bytes(
        parts: &[(&[u8], usize)],
        in_features: usize,
    ) -> Result<Self, String> {
        let total_out: usize = parts.iter().map(|(_, o)| *o).sum();
        let total_bytes: usize = parts.iter().map(|(b, _)| b.len()).sum();
        let mut combined = Vec::with_capacity(total_bytes);
        for &(raw, out_i) in parts {
            let expected = out_i * in_features * 2;
            if raw.len() != expected {
                return Err(format!(
                    "Concat BF16 slice mismatch: expected {expected} bytes for [{out_i}x{in_features}], got {}.",
                    raw.len()
                ));
            }
            combined.extend_from_slice(raw);
        }
        Self::from_bf16_bytes(&combined, total_out, in_features)
    }

    pub fn vram_bytes(&self) -> usize {
        self.buf.bytes
    }
}

/// GPU-resident group-32 symmetric Q4_0 weight matrix `[out_features, in_features]` (4.5 bits/weight!).
pub struct GpuQ4Matrix {
    pub out_features: usize,
    pub in_features: usize,
    pub qdata_buf: DeviceBuf,
    pub scales_buf: DeviceBuf,
}

impl GpuQ4Matrix {
    pub fn from_q4_matrix(mat: &Q4Matrix) -> Result<Self, String> {
        let qdata_buf = DeviceBuf::from_raw_bytes(&mat.qdata)?;
        let scales_buf = DeviceBuf::alloc_bytes(mat.scales_bf16.len() * 2)?;
        scales_buf.upload_u16_slice(&mat.scales_bf16)?;
        Ok(Self {
            out_features: mat.out_features,
            in_features: mat.in_features,
            qdata_buf,
            scales_buf,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.qdata_buf.bytes + self.scales_buf.bytes
    }
}

/// Unified GPU-resident linear projection weight: BF16 (rocBLAS) or Q4_0 (fused gfx1200 kernel).
pub enum GpuLinearWeight {
    Bf16(GpuBf16Matrix),
    Q4(GpuQ4Matrix),
}

impl GpuLinearWeight {
    pub fn in_features(&self) -> usize {
        match self {
            Self::Bf16(m) => m.in_features,
            Self::Q4(m) => m.in_features,
        }
    }

    pub fn out_features(&self) -> usize {
        match self {
            Self::Bf16(m) => m.out_features,
            Self::Q4(m) => m.out_features,
        }
    }

    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16(m) => m.vram_bytes(),
            Self::Q4(m) => m.vram_bytes(),
        }
    }
}

impl From<GpuBf16Matrix> for GpuLinearWeight {
    fn from(m: GpuBf16Matrix) -> Self {
        Self::Bf16(m)
    }
}

impl From<GpuQ4Matrix> for GpuLinearWeight {
    fn from(m: GpuQ4Matrix) -> Self {
        Self::Q4(m)
    }
}

/// RAII captured static HIP Graph for 1-submission 36-layer `M=1` decode on RX 9060 XT.
/// Tracks `(ws_generation, caches_ptr, caches_len, first_k_ptr)` so stale graphs after
/// `GpuWorkspace` reallocation or KV cache replacement can NEVER launch against freed VRAM!
pub struct GpuDecodeGraph {
    stream: HipStream,
    graph_exec: HipGraphExec,
    ws_generation: u64,
    caches_ptr: usize,
    caches_len: usize,
    first_k_ptr: usize,
}

impl GpuDecodeGraph {
    pub fn matches_buffers(&self, ws: &GpuWorkspace, caches: &[GpuLayerKvCache]) -> bool {
        let first_k = caches.first().map_or(0, |c| c.k_buf.ptr as usize);
        self.ws_generation == ws.generation()
            && self.caches_ptr == caches.as_ptr() as usize
            && self.caches_len == caches.len()
            && self.first_k_ptr == first_k
    }
}

impl Drop for GpuDecodeGraph {
    fn drop(&mut self) {
        if !self.graph_exec.is_null() {
            let _ = unsafe { hipGraphExecDestroy(self.graph_exec) };
            self.graph_exec = ptr::null_mut();
        }
        if !self.stream.is_null() {
            let _ = unsafe { hipStreamDestroy(self.stream) };
            self.stream = ptr::null_mut();
        }
    }
}

/// Live AMD ROCm GPU backend executing `rocblas_sgemm`, `rocblas_gemm_ex` (BF16),
/// fused `gfx1200` HIP kernels, and static HIP Graph `M=1` decode on RX 9060 XT.
pub struct RocmBackend {
    handle: RocblasHandle,
    device_info: RocmDeviceInfo,
    scratch_in: RefCell<Option<DeviceBuf>>,
    scratch_out: RefCell<Option<DeviceBuf>>,
    scratch_dequant_bf16: RefCell<Option<DeviceBuf>>,
}

impl RocmBackend {
    pub fn new() -> Result<Self, String> {
        let device_info = rocm_device_info()?;
        let mut handle: RocblasHandle = ptr::null_mut();
        check_rocblas(
            unsafe { rocblas_create_handle(&mut handle) },
            "rocblas_create_handle",
        )?;
        Ok(Self {
            handle,
            device_info,
            scratch_in: RefCell::new(None),
            scratch_out: RefCell::new(None),
            scratch_dequant_bf16: RefCell::new(None),
        })
    }

    pub fn device_info(&self) -> &RocmDeviceInfo {
        &self.device_info
    }

    fn ensure_scratch(slot: &RefCell<Option<DeviceBuf>>, min_bytes: usize) -> Result<(), String> {
        let mut guard = slot.borrow_mut();
        let needs_alloc = match guard.as_ref() {
            Some(buf) => buf.bytes < min_bytes,
            None => true,
        };
        if needs_alloc {
            let cap = min_bytes.next_power_of_two().max(4096);
            *guard = Some(DeviceBuf::alloc_bytes(cap)?);
        }
        Ok(())
    }

    fn gemm_bf16_raw_dev(
        &self,
        d_x_bf16: *const c_void,
        d_w_bf16: *const c_void,
        d_out_f32: *mut c_void,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        check_rocblas(
            unsafe {
                rocblas_gemm_ex(
                    self.handle,
                    ROCBLAS_OPERATION_TRANSPOSE,
                    ROCBLAS_OPERATION_NONE,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    (&alpha as *const f32).cast::<c_void>(),
                    d_w_bf16,
                    ROCBLAS_DATATYPE_BF16_R,
                    k as c_int,
                    d_x_bf16,
                    ROCBLAS_DATATYPE_BF16_R,
                    k as c_int,
                    (&beta as *const f32).cast::<c_void>(),
                    d_out_f32 as *const c_void,
                    ROCBLAS_DATATYPE_F32_R,
                    n as c_int,
                    d_out_f32,
                    ROCBLAS_DATATYPE_F32_R,
                    n as c_int,
                    ROCBLAS_DATATYPE_F32_R,
                    ROCBLAS_GEMM_ALGO_STANDARD,
                    0,
                    0,
                )
            },
            "rocblas_gemm_ex(BF16->F32)",
        )
    }

    fn gemm_bf16_dev(
        &self,
        d_x_bf16: *const c_void,
        w: &GpuBf16Matrix,
        d_out_f32: *mut c_void,
        m: usize,
    ) -> Result<(), String> {
        self.gemm_bf16_raw_dev(
            d_x_bf16,
            w.buf.ptr as *const c_void,
            d_out_f32,
            m,
            w.in_features,
            w.out_features,
        )
    }

    fn linear_q4_dev(
        &self,
        d_x_bf16: *const c_void,
        mat: &GpuQ4Matrix,
        d_out_f32: *mut c_void,
        m: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        // For prefill (M >= 4), dequantize Q4 once into reusable BF16 scratch and run RDNA 4 Tensor Cores!
        if m >= 4 {
            let w_bytes = mat.out_features * mat.in_features * 2;
            Self::ensure_scratch(&self.scratch_dequant_bf16, w_bytes)?;
            let w_guard = self.scratch_dequant_bf16.borrow();
            let d_w = w_guard.as_ref().unwrap();
            check_hip(
                unsafe {
                    tc_dequant_q4_to_bf16(
                        mat.qdata_buf.ptr.cast::<u8>(),
                        mat.scales_buf.ptr.cast::<u16>(),
                        d_w.ptr.cast::<u16>(),
                        mat.out_features as c_int,
                        mat.in_features as c_int,
                        stream,
                    )
                },
                "tc_dequant_q4_to_bf16",
            )?;
            return self.gemm_bf16_raw_dev(
                d_x_bf16,
                d_w.ptr as *const c_void,
                d_out_f32,
                m,
                mat.in_features,
                mat.out_features,
            );
        }
        check_hip(
            unsafe {
                tc_q4_gemm_bf16_in_f32_out(
                    d_x_bf16.cast::<u16>(),
                    mat.qdata_buf.ptr.cast::<u8>(),
                    mat.scales_buf.ptr.cast::<u16>(),
                    d_out_f32.cast::<f32>(),
                    m as c_int,
                    mat.out_features as c_int,
                    mat.in_features as c_int,
                    stream,
                )
            },
            "tc_q4_gemm_bf16_in_f32_out",
        )
    }

    fn linear_dev(
        &self,
        d_x_bf16: *const c_void,
        w: &GpuLinearWeight,
        d_out_f32: *mut c_void,
        m: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        match w {
            GpuLinearWeight::Bf16(mat) => self.gemm_bf16_dev(d_x_bf16, mat, d_out_f32, m),
            GpuLinearWeight::Q4(mat) => self.linear_q4_dev(d_x_bf16, mat, d_out_f32, m, stream),
        }
    }

    pub fn linear_q4(&self, x: &Tensor2D, w: &GpuQ4Matrix) -> Result<Tensor2D, String> {
        if x.cols != w.in_features {
            return Err(format!(
                "linear_q4 shape mismatch: x=[{}x{}], w=[{}x{}]",
                x.rows, x.cols, w.out_features, w.in_features
            ));
        }
        let (m, k, n) = (x.rows, x.cols, w.out_features);
        if m == 0 || k == 0 || n == 0 {
            return Ok(Tensor2D::zeros(m, n));
        }
        let x_bf16: Vec<u16> = x.data.iter().map(|&v| f32_to_bf16(v)).collect();
        let in_bytes = std::mem::size_of_val(x_bf16.as_slice());
        let out_bytes = m * n * std::mem::size_of::<f32>();

        Self::ensure_scratch(&self.scratch_in, in_bytes)?;
        Self::ensure_scratch(&self.scratch_out, out_bytes)?;
        let in_guard = self.scratch_in.borrow();
        let out_guard = self.scratch_out.borrow();
        let d_x = in_guard.as_ref().unwrap();
        let d_y = out_guard.as_ref().unwrap();
        d_x.upload_u16_slice(&x_bf16)?;

        self.linear_q4_dev(d_x.ptr as *const c_void, w, d_y.ptr, m, ptr::null_mut())?;
        let mut out = vec![0.0f32; m * n];
        d_y.copy_to_f32_slice(&mut out)?;
        Tensor2D::new(m, n, out)
    }

    pub fn linear_bf16(&self, x: &Tensor2D, w: &GpuBf16Matrix) -> Result<Tensor2D, String> {
        if x.cols != w.in_features {
            return Err(format!(
                "linear_bf16 shape mismatch: x=[{}x{}], w=[{}x{}]",
                x.rows, x.cols, w.out_features, w.in_features
            ));
        }
        let (m, k, n) = (x.rows, x.cols, w.out_features);
        if m == 0 || k == 0 || n == 0 {
            return Ok(Tensor2D::zeros(m, n));
        }

        let x_bf16: Vec<u16> = x.data.iter().map(|&v| f32_to_bf16(v)).collect();
        let in_bytes = std::mem::size_of_val(x_bf16.as_slice());
        let out_bytes = m * n * std::mem::size_of::<f32>();

        Self::ensure_scratch(&self.scratch_in, in_bytes)?;
        Self::ensure_scratch(&self.scratch_out, out_bytes)?;

        let in_guard = self.scratch_in.borrow();
        let out_guard = self.scratch_out.borrow();
        let d_x = in_guard.as_ref().unwrap();
        let d_y = out_guard.as_ref().unwrap();
        d_x.upload_u16_slice(&x_bf16)?;

        self.gemm_bf16_dev(d_x.ptr as *const c_void, w, d_y.ptr, m)?;

        let mut out = vec![0.0f32; m * n];
        d_y.copy_to_f32_slice(&mut out)?;
        Tensor2D::new(m, n, out)
    }

    pub fn kernel_rms_norm_bf16_parity(
        &self,
        x: &Tensor2D,
        w: &[f32],
        eps: f32,
    ) -> Result<Tensor2D, String> {
        let d_x = DeviceBuf::from_f32_slice(&x.data)?;
        let d_w = DeviceBuf::from_f32_slice(w)?;
        let d_out = DeviceBuf::alloc_bytes(x.data.len() * 2)?;
        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    d_x.ptr.cast::<f32>(),
                    d_w.ptr.cast::<f32>(),
                    d_out.ptr.cast::<u16>(),
                    x.rows as c_int,
                    x.cols as c_int,
                    eps,
                    ptr::null_mut(),
                )
            },
            "tc_rms_norm_f32_to_bf16",
        )?;
        let mut raw = vec![0u16; x.data.len()];
        d_out.copy_to_u16_slice(&mut raw)?;
        Tensor2D::new(x.rows, x.cols, raw.into_iter().map(bf16_to_f32).collect())
    }

    pub fn kernel_swiglu_bf16_parity(
        &self,
        gate: &Tensor2D,
        up: &Tensor2D,
    ) -> Result<Tensor2D, String> {
        let d_g = DeviceBuf::from_f32_slice(&gate.data)?;
        let d_u = DeviceBuf::from_f32_slice(&up.data)?;
        let d_out = DeviceBuf::alloc_bytes(gate.data.len() * 2)?;
        check_hip(
            unsafe {
                tc_swiglu_bf16(
                    d_g.ptr.cast::<f32>(),
                    d_u.ptr.cast::<f32>(),
                    d_out.ptr.cast::<u16>(),
                    gate.data.len() as c_int,
                    ptr::null_mut(),
                )
            },
            "tc_swiglu_bf16",
        )?;
        let mut raw = vec![0u16; gate.data.len()];
        d_out.copy_to_u16_slice(&mut raw)?;
        Tensor2D::new(
            gate.rows,
            gate.cols,
            raw.into_iter().map(bf16_to_f32).collect(),
        )
    }

    pub fn kernel_argmax_parity(&self, logits: &[f32]) -> Result<u32, String> {
        let d_l = DeviceBuf::from_f32_slice(logits)?;
        let d_idx = DeviceBuf::alloc_bytes(4)?;
        check_hip(
            unsafe {
                tc_argmax_f32(
                    d_l.ptr.cast::<f32>(),
                    logits.len() as c_int,
                    d_idx.ptr.cast::<u32>(),
                    ptr::null_mut(),
                )
            },
            "tc_argmax_f32",
        )?;
        let idx = d_idx.copy_to_u32_scalar()?;
        if idx == u32::MAX {
            return Err("NaN logit detected on GPU argmax.".to_string());
        }
        Ok(idx)
    }
}

impl Drop for RocmBackend {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { rocblas_destroy_handle(self.handle) };
            self.handle = ptr::null_mut();
        }
    }
}

impl TensorBackend for RocmBackend {
    fn name(&self) -> &'static str {
        "rocm-rocblas-gpu"
    }

    fn matmul(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String> {
        if a.cols != b.rows {
            return Err(format!(
                "matmul shape mismatch: [{}x{}] * [{}x{}]",
                a.rows, a.cols, b.rows, b.cols
            ));
        }
        let (m, k, n) = (a.rows, a.cols, b.cols);
        if m == 0 || k == 0 || n == 0 {
            return Ok(Tensor2D::zeros(m, n));
        }

        let d_a = DeviceBuf::from_f32_slice(&a.data)?;
        let d_b = DeviceBuf::from_f32_slice(&b.data)?;
        let d_c = DeviceBuf::alloc_bytes(m * n * std::mem::size_of::<f32>())?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        check_rocblas(
            unsafe {
                rocblas_sgemm(
                    self.handle,
                    ROCBLAS_OPERATION_NONE,
                    ROCBLAS_OPERATION_NONE,
                    n as c_int,
                    m as c_int,
                    k as c_int,
                    &alpha,
                    d_b.ptr.cast::<f32>(),
                    n as c_int,
                    d_a.ptr.cast::<f32>(),
                    k as c_int,
                    &beta,
                    d_c.ptr.cast::<f32>(),
                    n as c_int,
                )
            },
            "rocblas_sgemm",
        )?;
        check_hip(unsafe { hipDeviceSynchronize() }, "hipDeviceSynchronize")?;

        let mut out = vec![0.0f32; m * n];
        d_c.copy_to_f32_slice(&mut out)?;
        Tensor2D::new(m, n, out)
    }

    fn add(&self, a: &Tensor2D, b: &Tensor2D) -> Result<Tensor2D, String> {
        CpuBackend.add(a, b)
    }
    fn scale(&self, a: &Tensor2D, factor: f32) -> Tensor2D {
        CpuBackend.scale(a, factor)
    }
    fn rms_norm(&self, x: &Tensor2D, weight: &[f32], eps: f32) -> Result<Tensor2D, String> {
        CpuBackend.rms_norm(x, weight, eps)
    }
    fn silu(&self, x: &Tensor2D) -> Tensor2D {
        CpuBackend.silu(x)
    }
    fn softmax_rows(&self, x: &Tensor2D) -> Tensor2D {
        CpuBackend.softmax_rows(x)
    }
    fn log_softmax_rows(&self, x: &Tensor2D) -> Tensor2D {
        CpuBackend.log_softmax_rows(x)
    }
    fn sdpa(
        &self,
        q: &Tensor2D,
        k: &Tensor2D,
        v: &Tensor2D,
        causal_offset: Option<usize>,
    ) -> Result<Tensor2D, String> {
        CpuBackend.sdpa(q, k, v, causal_offset)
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
        CpuBackend.split_kv_lse(q, k_pre, v_pre, k_suf, v_suf, causal_suffix)
    }
}

/// Pre-allocated GPU-resident per-layer KV cache (`[max_seq, kv_dim]` f32 for K and V).
pub struct GpuLayerKvCache {
    k_buf: DeviceBuf,
    v_buf: DeviceBuf,
    pub max_seq: usize,
    pub kv_dim: usize,
    pub seq_len: usize,
}

impl GpuLayerKvCache {
    pub fn allocate(max_seq: usize, kv_dim: usize) -> Result<Self, String> {
        let bytes = max_seq
            .checked_mul(kv_dim)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "GpuLayerKvCache size overflow.".to_string())?;
        Ok(Self {
            k_buf: DeviceBuf::alloc_bytes(bytes)?,
            v_buf: DeviceBuf::alloc_bytes(bytes)?,
            max_seq,
            kv_dim,
            seq_len: 0,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.k_buf.vram_bytes() + self.v_buf.vram_bytes()
    }

    pub fn reset(&mut self) {
        self.seq_len = 0;
    }

    /// O(1) logical truncation for multi-turn KV prefix reuse (zero VRAM copy).
    pub fn truncate(&mut self, new_len: usize) {
        self.seq_len = self.seq_len.min(new_len);
    }
}

/// Reusable GPU-resident activation scratchpad shared across all 36 layers (zero per-token allocs).
pub struct GpuWorkspace {
    generation: u64,
    max_rows: usize,
    d_x: DeviceBuf,
    d_h_bf16: DeviceBuf,
    d_qkv: DeviceBuf,
    d_q: DeviceBuf,
    d_attn_bf16: DeviceBuf,
    d_o: DeviceBuf,
    d_gate_up: DeviceBuf,
    d_swiglu_bf16: DeviceBuf,
    d_mlp: DeviceBuf,
    d_expert_delta: DeviceBuf,
    d_last_h_bf16: DeviceBuf,
    d_logits: DeviceBuf,
    d_argmax: DeviceBuf,
    /// 2-int GPU metadata `[start_pos, kv_len]` updated per decode step for static HIP Graphs.
    d_pos_len: DeviceBuf,
}

impl GpuWorkspace {
    pub fn allocate(cfg: &ModelConfig, max_rows: usize) -> Result<Self, String> {
        let generation = WORKSPACE_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
        let rows = max_rows.max(1);
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        Ok(Self {
            generation,
            max_rows: rows,
            d_x: DeviceBuf::alloc_bytes(rows * d * 4)?,
            d_h_bf16: DeviceBuf::alloc_bytes(rows * d * 2)?,
            d_qkv: DeviceBuf::alloc_bytes(rows * (q_dim + 2 * kv_dim) * 4)?,
            d_q: DeviceBuf::alloc_bytes(rows * q_dim * 4)?,
            d_attn_bf16: DeviceBuf::alloc_bytes(rows * q_dim * 2)?,
            d_o: DeviceBuf::alloc_bytes(rows * d * 4)?,
            d_gate_up: DeviceBuf::alloc_bytes(rows * (2 * inter) * 4)?,
            d_swiglu_bf16: DeviceBuf::alloc_bytes(rows * inter * 2)?,
            d_mlp: DeviceBuf::alloc_bytes(rows * d * 4)?,
            d_expert_delta: DeviceBuf::alloc_bytes(rows * d.max(q_dim) * 4)?,
            d_last_h_bf16: DeviceBuf::alloc_bytes(d * 2)?,
            d_logits: DeviceBuf::alloc_bytes(cfg.vocab_size * 4)?,
            d_argmax: DeviceBuf::alloc_bytes(4)?,
            d_pos_len: DeviceBuf::alloc_bytes(8)?,
        })
    }

    /// Monotonic allocation generation ID; changes whenever `ensure_rows` reallocates VRAM buffers.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn ensure_rows(&mut self, cfg: &ModelConfig, rows: usize) -> Result<(), String> {
        if rows <= self.max_rows {
            return Ok(());
        }
        *self = Self::allocate(cfg, rows.next_power_of_two())?;
        Ok(())
    }
}

/// One GPU-resident BF16 transformer block with fused `w_qkv` and `w_gate_up` (4 GEMMs/layer!).
pub struct GpuTransformerBlock {
    pub layer_idx: usize,
    pub num_q_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub use_rope: bool,
    pub norm1_gpu: DeviceBuf,
    pub norm2_gpu: DeviceBuf,
    /// Fused `[W_q; W_k; W_v]` of shape `[q_dim + 2 * kv_dim, hidden_size]`.
    pub w_qkv: GpuLinearWeight,
    pub w_o: GpuLinearWeight,
    /// Fused `[W_gate; W_up]` of shape `[2 * intermediate_size, hidden_size]`.
    pub w_gate_up: GpuLinearWeight,
    pub w_down: GpuLinearWeight,
    pub q_experts: GatedExpertBank,
    pub o_experts: GatedExpertBank,
    pub mlp_experts: GatedExpertBank,
}

struct ExpertDeltaDims {
    rows: usize,
    in_dim: usize,
    out_dim: usize,
}

fn apply_gpu_expert_delta(
    bank: &mut GatedExpertBank,
    d_in_bf16: &DeviceBuf,
    dims: ExpertDeltaDims,
    d_target_f32: &DeviceBuf,
    d_delta: &DeviceBuf,
    stream: *mut c_void,
) -> Result<(), String> {
    if !bank.has_nonzero_output() {
        return Ok(());
    }
    let mut raw_in = vec![0u16; dims.rows * dims.in_dim];
    d_in_bf16.copy_to_u16_slice(&mut raw_in)?;
    let x_f32 = Tensor2D::new(
        dims.rows,
        dims.in_dim,
        raw_in.into_iter().map(bf16_to_f32).collect(),
    )?;
    let (delta, _) = bank.forward(&CpuBackend, &x_f32)?;
    if delta.rows != dims.rows || delta.cols != dims.out_dim {
        return Err(format!(
            "GPU expert delta shape mismatch: got [{}x{}], expected [{}x{}].",
            delta.rows, delta.cols, dims.rows, dims.out_dim
        ));
    }
    d_delta.upload_f32_slice(&delta.data)?;
    check_hip(
        unsafe {
            tc_add_residual_f32(
                d_target_f32.ptr.cast::<f32>(),
                d_delta.ptr.cast::<f32>(),
                (dims.rows * dims.out_dim) as c_int,
                stream,
            )
        },
        "tc_add_residual_f32(expert_delta)",
    )
}

impl GpuTransformerBlock {
    pub fn has_nonzero_experts(&self) -> bool {
        self.q_experts.has_nonzero_output()
            || self.o_experts.has_nonzero_output()
            || self.mlp_experts.has_nonzero_output()
    }

    /// Executes the entire transformer block inside GPU VRAM on the default stream (4 fused GEMMs + 4 fused kernels).
    pub fn forward_in_place_gpu(
        &mut self,
        gpu: &RocmBackend,
        rows: usize,
        start_pos: usize,
        cache: &mut GpuLayerKvCache,
        ws: &GpuWorkspace,
    ) -> Result<(), String> {
        self.forward_in_place_on_stream(gpu, (rows, start_pos), cache, ws, ptr::null_mut(), false)
    }

    fn forward_in_place_on_stream(
        &mut self,
        gpu: &RocmBackend,
        (rows, start_pos): (usize, usize),
        cache: &mut GpuLayerKvCache,
        ws: &GpuWorkspace,
        stream: *mut c_void,
        use_dev_pos: bool,
    ) -> Result<(), String> {
        let d = self.w_qkv.in_features();
        let q_dim = self.num_q_heads * self.head_dim;
        let inter = self.w_down.in_features();

        if self.head_dim > 256 {
            return Err(format!(
                "Unsupported head_dim={} > 256 for fused GPU GQA SDPA kernel.",
                self.head_dim
            ));
        }
        if !use_dev_pos {
            if start_pos == 0 {
                cache.reset();
            }
            if start_pos + rows > cache.max_seq {
                return Err(format!(
                    "GPU KV cache overflow at layer {}: {} + {} > max_seq {}",
                    self.layer_idx, start_pos, rows, cache.max_seq
                ));
            }
        }
        let d_pos_ptr = if use_dev_pos {
            ws.d_pos_len.ptr.cast::<i32>() as *const i32
        } else {
            ptr::null()
        };

        // 1. Fused RMSNorm(d_x) -> d_h_bf16
        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    ws.d_x.ptr.cast::<f32>(),
                    self.norm1_gpu.ptr.cast::<f32>(),
                    ws.d_h_bf16.ptr.cast::<u16>(),
                    rows as c_int,
                    d as c_int,
                    self.rms_norm_eps,
                    stream,
                )
            },
            "tc_rms_norm_f32_to_bf16(norm1)",
        )?;

        // 2. Single fused QKV GEMM -> Split + RoPE(Q,K) + KV Cache Append in ONE kernel!
        gpu.linear_dev(
            ws.d_h_bf16.ptr as *const c_void,
            &self.w_qkv,
            ws.d_qkv.ptr,
            rows,
            stream,
        )?;
        check_hip(
            unsafe {
                tc_split_qkv_rope_kv_append(
                    ws.d_qkv.ptr.cast::<f32>(),
                    ws.d_q.ptr.cast::<f32>(),
                    cache.k_buf.ptr.cast::<f32>(),
                    cache.v_buf.ptr.cast::<f32>(),
                    rows as c_int,
                    self.num_q_heads as c_int,
                    self.num_kv_heads as c_int,
                    self.head_dim as c_int,
                    start_pos as c_int,
                    d_pos_ptr,
                    i32::from(self.use_rope),
                    self.rope_theta,
                    stream,
                )
            },
            "tc_split_qkv_rope_kv_append",
        )?;
        if !use_dev_pos {
            apply_gpu_expert_delta(
                &mut self.q_experts,
                &ws.d_h_bf16,
                ExpertDeltaDims { rows, in_dim: d, out_dim: q_dim },
                &ws.d_q,
                &ws.d_expert_delta,
                stream,
            )?;
            cache.seq_len = cache.seq_len.max(start_pos + rows);
        }

        // 3. Fused Causal GQA Online-Softmax SDPA -> d_attn_bf16
        check_hip(
            unsafe {
                tc_gqa_sdpa_f32_to_bf16(
                    ws.d_q.ptr.cast::<f32>(),
                    cache.k_buf.ptr.cast::<f32>(),
                    cache.v_buf.ptr.cast::<f32>(),
                    ws.d_attn_bf16.ptr.cast::<u16>(),
                    rows as c_int,
                    cache.seq_len as c_int,
                    start_pos as c_int,
                    d_pos_ptr,
                    self.num_q_heads as c_int,
                    self.num_kv_heads as c_int,
                    self.head_dim as c_int,
                    stream,
                )
            },
            "tc_gqa_sdpa_f32_to_bf16",
        )?;

        // 4. Output projection (+ o_experts) + in-place residual add
        gpu.linear_dev(
            ws.d_attn_bf16.ptr as *const c_void,
            &self.w_o,
            ws.d_o.ptr,
            rows,
            stream,
        )?;
        if !use_dev_pos {
            apply_gpu_expert_delta(
                &mut self.o_experts,
                &ws.d_attn_bf16,
                ExpertDeltaDims { rows, in_dim: q_dim, out_dim: d },
                &ws.d_o,
                &ws.d_expert_delta,
                stream,
            )?;
        }
        check_hip(
            unsafe {
                tc_add_residual_f32(
                    ws.d_x.ptr.cast::<f32>(),
                    ws.d_o.ptr.cast::<f32>(),
                    (rows * d) as c_int,
                    stream,
                )
            },
            "tc_add_residual_f32(attn)",
        )?;

        // 5. Fused RMSNorm -> single fused Gate+Up GEMM -> fused SwiGLU -> Down GEMM -> residual add
        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    ws.d_x.ptr.cast::<f32>(),
                    self.norm2_gpu.ptr.cast::<f32>(),
                    ws.d_h_bf16.ptr.cast::<u16>(),
                    rows as c_int,
                    d as c_int,
                    self.rms_norm_eps,
                    stream,
                )
            },
            "tc_rms_norm_f32_to_bf16(norm2)",
        )?;
        gpu.linear_dev(
            ws.d_h_bf16.ptr as *const c_void,
            &self.w_gate_up,
            ws.d_gate_up.ptr,
            rows,
            stream,
        )?;
        check_hip(
            unsafe {
                tc_swiglu_fused_bf16(
                    ws.d_gate_up.ptr.cast::<f32>(),
                    ws.d_swiglu_bf16.ptr.cast::<u16>(),
                    rows as c_int,
                    inter as c_int,
                    stream,
                )
            },
            "tc_swiglu_fused_bf16",
        )?;
        gpu.linear_dev(
            ws.d_swiglu_bf16.ptr as *const c_void,
            &self.w_down,
            ws.d_mlp.ptr,
            rows,
            stream,
        )?;
        if !use_dev_pos {
            apply_gpu_expert_delta(
                &mut self.mlp_experts,
                &ws.d_h_bf16,
                ExpertDeltaDims { rows, in_dim: d, out_dim: d },
                &ws.d_mlp,
                &ws.d_expert_delta,
                stream,
            )?;
        }
        check_hip(
            unsafe {
                tc_add_residual_f32(
                    ws.d_x.ptr.cast::<f32>(),
                    ws.d_mlp.ptr.cast::<f32>(),
                    (rows * d) as c_int,
                    stream,
                )
            },
            "tc_add_residual_f32(mlp)",
        )?;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        self.w_qkv.vram_bytes()
            + self.w_o.vram_bytes()
            + self.w_gate_up.vram_bytes()
            + self.w_down.vram_bytes()
            + self.norm1_gpu.vram_bytes()
            + self.norm2_gpu.vram_bytes()
    }
}

/// Full 36-layer GPU-resident BF16 `SmolLM3-3B` model (~5.73 GiB VRAM on RX 9060 XT 16 GB).
pub struct GpuResidentModel {
    pub config: ModelConfig,
    pub blocks: Vec<GpuTransformerBlock>,
    pub final_norm_gpu: DeviceBuf,
    pub embed_tokens_bf16_host: Vec<u16>,
    pub lm_head_gpu: GpuLinearWeight,
}

impl GpuResidentModel {
    pub fn total_vram_bytes(&self) -> usize {
        let blocks_bytes: usize = self.blocks.iter().map(|b| b.vram_bytes()).sum();
        blocks_bytes + self.lm_head_gpu.vram_bytes() + self.final_norm_gpu.vram_bytes()
    }

    pub fn has_any_nonzero_experts(&self) -> bool {
        self.blocks.iter().any(|b| b.has_nonzero_experts())
    }

    /// Number of expert slots currently installed on the top-half transformer layers.
    pub fn top_half_expert_slots(&self) -> usize {
        let split = self.blocks.len() / 2;
        self.blocks
            .get(split)
            .map_or(0, |b| b.q_experts.experts.len())
    }

    /// Atomically spawns a zero-initialized expert slot across all top-half layers (`layers >= N/2`).
    /// Preserves exact zero output delta and zero KV cache invalidation (v10 Architectural Invariant).
    pub fn spawn_zero_init_expert_slot_top_half(
        &mut self,
        label: &str,
        max_hot_slots: usize,
    ) -> Result<usize, String> {
        let split = self.blocks.len() / 2;
        for block in self.blocks.iter().skip(split) {
            if block.q_experts.experts.len() >= max_hot_slots
                || block.o_experts.experts.len() >= max_hot_slots
                || block.mlp_experts.experts.len() >= max_hot_slots
            {
                return Err(format!(
                    "GPU top-half expert slot ceiling reached ({max_hot_slots}) at layer {}.",
                    block.layer_idx
                ));
            }
        }
        for block in self.blocks.iter_mut().skip(split) {
            let base = (block.layer_idx as u64 + 1) * 1009;
            block.q_experts.spawn_zero_init(label.to_string(), base + 1);
            block.o_experts.spawn_zero_init(label.to_string(), base + 2);
            block.mlp_experts.spawn_zero_init(label.to_string(), base + 3);
        }
        Ok(self.top_half_expert_slots())
    }

    /// Trims top-half GPU expert banks back to `target_slots` on daemon `ROLLBACK`.
    pub fn trim_top_half_expert_slots(&mut self, target_slots: usize) -> usize {
        let split = self.blocks.len() / 2;
        for block in self.blocks.iter_mut().skip(split) {
            block.q_experts.truncate_slots(target_slots);
            block.o_experts.truncate_slots(target_slots);
            block.mlp_experts.truncate_slots(target_slots);
        }
        self.top_half_expert_slots()
    }

    pub fn new_gpu_kv_caches(&self, max_seq: usize) -> Result<Vec<GpuLayerKvCache>, String> {
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        (0..self.blocks.len())
            .map(|_| GpuLayerKvCache::allocate(max_seq, kv_dim))
            .collect()
    }

    pub fn embed_token_ids(&self, token_ids: &[u32]) -> Result<Vec<f32>, String> {
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let mut data = Vec::with_capacity(token_ids.len() * d);
        for &id in token_ids {
            let idx = id as usize;
            if idx >= vocab {
                return Err(format!("Token id {id} out of range (vocab={vocab})."));
            }
            let start = idx * d;
            for &bits in &self.embed_tokens_bf16_host[start..start + d] {
                data.push(bf16_to_f32(bits));
            }
        }
        Ok(data)
    }

    fn run_layers_and_lm_head_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<(), String> {
        if token_ids.is_empty() {
            return Err("Cannot run GPU forward on empty token_ids.".to_string());
        }
        if caches.len() != self.blocks.len() {
            return Err(format!(
                "GPU KV cache count mismatch: got {}, expected {}.",
                caches.len(),
                self.blocks.len()
            ));
        }
        let rows = token_ids.len();
        ws.ensure_rows(&self.config, rows)?;

        let emb = self.embed_token_ids(token_ids)?;
        ws.d_x.upload_f32_slice(&emb)?;

        for (block, cache) in self.blocks.iter_mut().zip(caches.iter_mut()) {
            block.forward_in_place_gpu(gpu, rows, start_pos, cache, ws)?;
        }

        let d = self.config.hidden_size;
        let last_row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add((rows - 1) * d) };
        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    last_row_ptr,
                    self.final_norm_gpu.ptr.cast::<f32>(),
                    ws.d_last_h_bf16.ptr.cast::<u16>(),
                    1,
                    d as c_int,
                    self.config.rms_norm_eps,
                    ptr::null_mut(),
                )
            },
            "tc_rms_norm_f32_to_bf16(final)",
        )?;
        gpu.linear_dev(
            ws.d_last_h_bf16.ptr as *const c_void,
            &self.lm_head_gpu,
            ws.d_logits.ptr,
            1,
            ptr::null_mut(),
        )
    }

    /// Captures a static 1-submission HIP Graph for all 36 layers + LM head + argmax (`M=1` decode).
    /// Always unwinds `hipStreamEndCapture` and restores `rocblas_set_stream(null)` on any error.
    pub fn capture_decode_graph(
        &mut self,
        gpu: &RocmBackend,
        caches: &mut [GpuLayerKvCache],
        ws: &GpuWorkspace,
    ) -> Result<GpuDecodeGraph, String> {
        if caches.len() != self.blocks.len() {
            return Err("GPU KV cache count mismatch during HIP Graph capture.".to_string());
        }
        let ws_generation = ws.generation();
        let caches_ptr = caches.as_ptr() as usize;
        let caches_len = caches.len();
        let first_k_ptr = caches.first().map_or(0, |c| c.k_buf.ptr as usize);

        let mut stream: HipStream = ptr::null_mut();
        check_hip(unsafe { hipStreamCreate(&mut stream) }, "hipStreamCreate")?;
        check_rocblas(
            unsafe { rocblas_set_stream(gpu.handle, stream) },
            "rocblas_set_stream(capture)",
        )?;

        let mut capturing = false;
        let capture_res = (|| -> Result<HipGraphExec, String> {
            check_hip(
                unsafe { hipStreamBeginCapture(stream, HIP_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
                "hipStreamBeginCapture",
            )?;
            capturing = true;
            for (block, cache) in self.blocks.iter_mut().zip(caches.iter_mut()) {
                block.forward_in_place_on_stream(gpu, (1, 0), cache, ws, stream, true)?;
            }
            let d = self.config.hidden_size;
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        ws.d_x.ptr.cast::<f32>(),
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_last_h_bf16.ptr.cast::<u16>(),
                        1,
                        d as c_int,
                        self.config.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(graph_final)",
            )?;
            gpu.linear_dev(
                ws.d_last_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                ws.d_logits.ptr,
                1,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_argmax_f32(
                        ws.d_logits.ptr.cast::<f32>(),
                        self.config.vocab_size as c_int,
                        ws.d_argmax.ptr.cast::<u32>(),
                        stream,
                    )
                },
                "tc_argmax_f32(graph)",
            )?;
            let mut graph: HipGraph = ptr::null_mut();
            capturing = false;
            check_hip(
                unsafe { hipStreamEndCapture(stream, &mut graph) },
                "hipStreamEndCapture",
            )?;
            let mut graph_exec: HipGraphExec = ptr::null_mut();
            let inst = unsafe { hipGraphInstantiateWithFlags(&mut graph_exec, graph, 0) };
            let _ = unsafe { hipGraphDestroy(graph) };
            check_hip(inst, "hipGraphInstantiateWithFlags")?;
            Ok(graph_exec)
        })();

        // Unwind any aborted capture cleanly before destroying stream (prevents poisoned HIP state).
        if capturing {
            let mut partial_graph: HipGraph = ptr::null_mut();
            if unsafe { hipStreamEndCapture(stream, &mut partial_graph) } == HIP_SUCCESS
                && !partial_graph.is_null()
            {
                let _ = unsafe { hipGraphDestroy(partial_graph) };
            }
        }
        // Always restore rocBLAS handle to default stream 0.
        let _ = unsafe { rocblas_set_stream(gpu.handle, ptr::null_mut()) };

        match capture_res {
            Ok(graph_exec) => Ok(GpuDecodeGraph {
                stream,
                graph_exec,
                ws_generation,
                caches_ptr,
                caches_len,
                first_k_ptr,
            }),
            Err(e) => {
                let _ = unsafe { hipStreamDestroy(stream) };
                Err(e)
            }
        }
    }

    /// Executes one `M=1` decode step via a captured static HIP Graph (ONE WDDM submission!).
    /// Refuses to launch if `ws` was reallocated or `caches` moved since capture (zero UAF).
    pub fn forward_decode_graphed(
        &self,
        token_id: u32,
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &GpuWorkspace,
        graph: &GpuDecodeGraph,
    ) -> Result<u32, String> {
        if !graph.matches_buffers(ws, caches) {
            return Err(
                "GpuDecodeGraph invalidated by workspace/cache reallocation; re-capture before launch."
                    .to_string(),
            );
        }
        if let Some(c0) = caches.first() {
            if start_pos + 1 > c0.max_seq {
                return Err(format!(
                    "GPU KV cache overflow during graphed decode: {} >= {}",
                    start_pos + 1,
                    c0.max_seq
                ));
            }
        }
        if start_pos == 0 {
            for cache in caches.iter_mut() {
                cache.reset();
            }
        }
        let emb = self.embed_token_ids(&[token_id])?;
        ws.d_x.upload_f32_slice(&emb)?;
        let pos_len = [start_pos as i32, (start_pos + 1) as i32];
        ws.d_pos_len.upload_i32_slice(&pos_len)?;

        check_hip(
            unsafe { hipGraphLaunch(graph.graph_exec, graph.stream) },
            "hipGraphLaunch",
        )?;
        check_hip(
            unsafe { hipStreamSynchronize(graph.stream) },
            "hipStreamSynchronize(graph)",
        )?;

        for cache in caches.iter_mut() {
            cache.seq_len = cache.seq_len.max(start_pos + 1);
        }
        let idx = ws.d_argmax.copy_to_u32_scalar()?;
        if idx == u32::MAX {
            return Err("NaN logit detected on GPU graphed argmax.".to_string());
        }
        Ok(idx)
    }

    /// Eager 100% GPU-resident step returning the greedy next token ID via 4-byte D2H argmax.
    pub fn forward_step_gpu_argmax(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<u32, String> {
        self.run_layers_and_lm_head_gpu(gpu, token_ids, start_pos, caches, ws)?;
        check_hip(
            unsafe {
                tc_argmax_f32(
                    ws.d_logits.ptr.cast::<f32>(),
                    self.config.vocab_size as c_int,
                    ws.d_argmax.ptr.cast::<u32>(),
                    ptr::null_mut(),
                )
            },
            "tc_argmax_f32",
        )?;
        let idx = ws.d_argmax.copy_to_u32_scalar()?;
        if idx == u32::MAX {
            return Err("NaN logit detected on GPU argmax.".to_string());
        }
        Ok(idx)
    }

    /// 100% GPU-resident forward pass returning full final-token logits `[vocab_size]` for top-p / KL gates.
    pub fn forward_last_logits_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<f32>, String> {
        self.run_layers_and_lm_head_gpu(gpu, token_ids, start_pos, caches, ws)?;
        let mut logits = vec![0.0f32; self.config.vocab_size];
        ws.d_logits.copy_to_f32_slice(&mut logits)?;
        Ok(logits)
    }
}

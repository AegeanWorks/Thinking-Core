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

/// Maximum expert rank supported by the device-resident single-slot fast path.
const MAX_EXPERT_RANK: usize = 1024;

type HipError = c_int;
type RocblasStatus = c_int;
type RocblasHandle = *mut c_void;
type HipStream = *mut c_void;
type HipGraph = *mut c_void;
type HipGraphExec = *mut c_void;

const HIP_SUCCESS: HipError = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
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
    fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size_bytes: usize,
        kind: c_int,
        stream: HipStream,
    ) -> HipError;
    fn hipMemsetAsync(
        dst: *mut c_void,
        value: c_int,
        size_bytes: usize,
        stream: HipStream,
    ) -> HipError;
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
    fn tc_argmax_f32_rows(
        logits: *const f32,
        rows: c_int,
        n: c_int,
        out_idx: *mut u32,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_cast_bf16_to_f32(
        in_bf16: *const u16,
        out_f32: *mut f32,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_add_strided_f32(
        dst: *mut f32,
        src: *const f32,
        rows: c_int,
        cols: c_int,
        dst_stride: c_int,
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
    fn tc_q4_gemm_multirow_bf16_in_f32_out(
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
    fn tc_split_qkv_rope_append_kv_batched(
        qkv: *const f32,
        q_out: *mut f32,
        k_cache: *mut f32,
        v_cache: *mut f32,
        batch: c_int,
        max_seq: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        d_batch_pos: *const i32,
        d_slot_ids: *const i32,
        use_rope: c_int,
        theta: f32,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_gqa_sdpa_f32_to_bf16_batched(
        q: *const f32,
        k_cache: *const f32,
        v_cache: *const f32,
        out_bf16: *mut u16,
        batch: c_int,
        max_seq: c_int,
        d_batch_pos: *const i32,
        d_slot_ids: *const i32,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_cross_entropy_grad_f32_to_bf16(
        logits: *const f32,
        targets: *const i32,
        grad_bf16: *mut u16,
        out_nll: *mut f32,
        rows: c_int,
        vocab: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_swiglu_backward_f32_to_bf16(
        d_act: *const f32,
        gate_up: *const f32,
        d_gate_up_bf16: *mut u16,
        rows: c_int,
        inter: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_f32_to_bf16(
        src: *const f32,
        dst: *mut u16,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_bf16_to_f32_offset(
        src: *const u16,
        dst: *mut f32,
        elem_offset: usize,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_sub_f32_offset(
        a: *const f32,
        b: *const f32,
        out: *mut f32,
        elem_offset: usize,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_scale_f32(
        src: *const f32,
        dst: *mut f32,
        scale: f32,
        n: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_scale_rows_f32(
        src: *const f32,
        row_scales: *const f32,
        dst: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_rms_norm_backward_f32(
        d_y: *const f32,
        x: *const f32,
        w: *const f32,
        dst_dx: *mut f32,
        rows: c_int,
        d: c_int,
        eps: f32,
        add_to_dst: c_int,
        stream: *mut c_void,
    ) -> HipError;
    fn tc_sample_top_p_rows_f32(
        logits: *const f32,
        temps: *const f32,
        top_ps: *const f32,
        seeds: *const u64,
        out_ids: *mut u32,
        rows: c_int,
        vocab: c_int,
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

    pub fn from_i32_slice(data: &[i32]) -> Result<Self, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc_bytes(bytes)?;
        buf.upload_i32_slice(data)?;
        Ok(buf)
    }

    fn copy_from_device_async(
        &self,
        src: &DeviceBuf,
        bytes: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if bytes > self.bytes || bytes > src.bytes {
            return Err(format!(
                "DeviceBuf async D2D copy overflow: requested {bytes} bytes, dst={}, src={}",
                self.bytes, src.bytes
            ));
        }
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpyAsync(
                        self.ptr,
                        src.ptr as *const c_void,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "hipMemcpyAsync(D2D)",
            )?;
        }
        Ok(())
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

    pub fn upload_u64_slice(&self, data: &[u64]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(data);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf u64 upload overflow: requested {bytes} bytes, capacity {}",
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
                "hipMemcpy(H2D u64)",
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

    pub fn copy_offset_to_f32_slice(&self, elem_offset: usize, out: &mut [f32]) -> Result<(), String> {
        let off_bytes = elem_offset
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "DeviceBuf f32 offset overflow.".to_string())?;
        let bytes = std::mem::size_of_val(out);
        let end_bytes = off_bytes
            .checked_add(bytes)
            .ok_or_else(|| "DeviceBuf f32 offset+len overflow.".to_string())?;
        if end_bytes > self.bytes {
            return Err(format!(
                "DeviceBuf f32 offset copy overflow: end {end_bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            let src = unsafe { self.ptr.cast::<u8>().add(off_bytes) as *const c_void };
            check_hip(
                unsafe {
                    hipMemcpy(
                        out.as_mut_ptr().cast::<c_void>(),
                        src,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "hipMemcpy(D2H f32 offset)",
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

    pub fn copy_offset_to_u16_slice(&self, elem_offset: usize, out: &mut [u16]) -> Result<(), String> {
        let off_bytes = elem_offset
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| "DeviceBuf bf16 offset overflow.".to_string())?;
        let bytes = std::mem::size_of_val(out);
        let end_bytes = off_bytes
            .checked_add(bytes)
            .ok_or_else(|| "DeviceBuf bf16 offset+len overflow.".to_string())?;
        if end_bytes > self.bytes {
            return Err(format!(
                "DeviceBuf bf16 offset copy overflow: end {end_bytes} bytes, capacity {}",
                self.bytes
            ));
        }
        if bytes > 0 {
            let src = unsafe { self.ptr.cast::<u8>().add(off_bytes) as *const c_void };
            check_hip(
                unsafe {
                    hipMemcpy(
                        out.as_mut_ptr().cast::<c_void>(),
                        src,
                        bytes,
                        HIP_MEMCPY_DEVICE_TO_HOST,
                    )
                },
                "hipMemcpy(D2H bf16 offset)",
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

    pub fn copy_to_u32_slice(&self, out: &mut [u32]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf u32 copy overflow: requested {bytes} bytes, capacity {}",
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
                "hipMemcpy(D2H u32 slice)",
            )?;
        }
        Ok(())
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
/// Tracks `(ws_generation, caches_ptr, caches_len, caches_hash, expert_revision_hash)` so stale
/// graphs after `GpuWorkspace` reallocation, ANY layer's KV cache replacement, or expert updates
/// can NEVER launch against freed VRAM or stale adapter weights!
pub struct GpuDecodeGraph {
    stream: HipStream,
    graph_exec: HipGraphExec,
    ws_generation: u64,
    caches_ptr: usize,
    caches_len: usize,
    caches_hash: u64,
    expert_revision_hash: u64,
}

impl GpuDecodeGraph {
    fn compute_caches_hash(caches: &[GpuLayerKvCache]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        for c in caches {
            mix(c.cache_gen);
            mix(c.k_buf.ptr as u64);
            mix(c.v_buf.ptr as u64);
        }
        h
    }

    pub fn matches_buffers(&self, ws: &GpuWorkspace, caches: &[GpuLayerKvCache]) -> bool {
        self.ws_generation == ws.generation()
            && self.caches_ptr == caches.as_ptr() as usize
            && self.caches_len == caches.len()
            && self.caches_hash == Self::compute_caches_hash(caches)
    }

    pub fn matches_model(
        &self,
        ws: &GpuWorkspace,
        caches: &[GpuLayerKvCache],
        model: &GpuResidentModel,
    ) -> bool {
        self.matches_buffers(ws, caches)
            && self.expert_revision_hash == model.expert_revision_hash()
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
    scratch_ce_grad_bf16: RefCell<Option<DeviceBuf>>,
    scratch_ce_targets: RefCell<Option<DeviceBuf>>,
    scratch_ce_nll: RefCell<Option<DeviceBuf>>,
    scratch_ce_out: RefCell<Option<DeviceBuf>>,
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
            scratch_ce_grad_bf16: RefCell::new(None),
            scratch_ce_targets: RefCell::new(None),
            scratch_ce_nll: RefCell::new(None),
            scratch_ce_out: RefCell::new(None),
        })
    }

    pub fn device_info(&self) -> &RocmDeviceInfo {
        &self.device_info
    }

    /// Releases cached GPU scratch buffers (e.g. ~525 MiB Q4 dequant scratch) to reclaim VRAM
    /// between training and evaluation phases.
    pub fn release_scratch(&self) {
        *self.scratch_in.borrow_mut() = None;
        *self.scratch_out.borrow_mut() = None;
        *self.scratch_dequant_bf16.borrow_mut() = None;
        *self.scratch_ce_grad_bf16.borrow_mut() = None;
        *self.scratch_ce_targets.borrow_mut() = None;
        *self.scratch_ce_nll.borrow_mut() = None;
        *self.scratch_ce_out.borrow_mut() = None;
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
        // Batched decode & speculative verification (2..=32 rows) share fused Q4 weight passes:
        // 2..=8 uses 2-col x 8-row multirow, 9..=32 uses 1-col x 16-row wide16 (zero BF16 VRAM bounce!).
        if (2..=32).contains(&m) {
            return check_hip(
                unsafe {
                    tc_q4_gemm_multirow_bf16_in_f32_out(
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
                "tc_q4_gemm_multirow_bf16_in_f32_out",
            );
        }
        // For large prefill (M >= 33), dequantize Q4 once into reusable BF16 scratch and
        // run RDNA 4 Tensor Cores; the BF16 copy then amortizes across many rows.
        if m >= 33 {
            let w_bytes = mat
                .out_features
                .checked_mul(mat.in_features)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| "Q4 dequant scratch byte size overflow.".to_string())?;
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

    fn linear_dev_cached(
        &self,
        d_x_bf16: *const c_void,
        w: &GpuLinearWeight,
        cached_bf16: Option<&DeviceBuf>,
        d_out_f32: *mut c_void,
        m: usize,
        stream: HipStream,
    ) -> Result<(), String> {
        if let Some(buf) = cached_bf16 {
            let need = w
                .out_features()
                .checked_mul(w.in_features())
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| "linear_dev_cached weight byte size overflow.".to_string())?;
            if buf.bytes < need {
                return Err(format!(
                    "linear_dev_cached buffer too small: have {} bytes, need {need} bytes.",
                    buf.bytes
                ));
            }
            return self.gemm_bf16_raw_dev(
                d_x_bf16,
                buf.ptr as *const c_void,
                d_out_f32,
                m,
                w.in_features(),
                w.out_features(),
            );
        }
        self.linear_dev(d_x_bf16, w, d_out_f32, m, stream)
    }

    /// Computes exact backward transpose projection `d_x[M, in_features] = d_y[M, out_features] @ W[out_features, in_features]`
    /// on GPU via `rocblas_gemm_ex` (BF16 inputs, F32 accumulation).
    pub fn linear_transpose_bf16_gpu(
        &self,
        d_y: &[f32],
        w: &GpuLinearWeight,
        num_rows: usize,
    ) -> Result<Vec<f32>, String> {
        let out_f = w.out_features();
        let in_f = w.in_features();
        if num_rows == 0 || d_y.len() != num_rows * out_f {
            return Err(format!(
                "linear_transpose_bf16_gpu shape mismatch: len={}, rows={num_rows}, out={out_f}.",
                d_y.len()
            ));
        }
        let d_y_bf16: Vec<u16> = d_y.iter().map(|&v| f32_to_bf16(v)).collect();
        let dy_bytes = d_y_bf16
            .len()
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| "linear_transpose_bf16_gpu d_y byte overflow.".to_string())?;
        let dx_bytes = num_rows
            .checked_mul(in_f)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "linear_transpose_bf16_gpu d_x byte overflow.".to_string())?;
        Self::ensure_scratch(&self.scratch_in, dy_bytes)?;
        Self::ensure_scratch(&self.scratch_out, dx_bytes)?;
        let in_guard = self.scratch_in.borrow();
        let out_guard = self.scratch_out.borrow();
        let d_y_buf = in_guard.as_ref().unwrap();
        let d_x_buf = out_guard.as_ref().unwrap();
        d_y_buf.upload_u16_slice(&d_y_bf16)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let launch_gemm = |d_w_bf16: *const c_void| -> Result<(), String> {
            check_rocblas(
                unsafe {
                    rocblas_gemm_ex(
                        self.handle,
                        ROCBLAS_OPERATION_NONE,
                        ROCBLAS_OPERATION_NONE,
                        in_f as c_int,
                        num_rows as c_int,
                        out_f as c_int,
                        (&alpha as *const f32).cast::<c_void>(),
                        d_w_bf16,
                        ROCBLAS_DATATYPE_BF16_R,
                        in_f as c_int,
                        d_y_buf.ptr as *const c_void,
                        ROCBLAS_DATATYPE_BF16_R,
                        out_f as c_int,
                        (&beta as *const f32).cast::<c_void>(),
                        d_x_buf.ptr as *const c_void,
                        ROCBLAS_DATATYPE_F32_R,
                        in_f as c_int,
                        d_x_buf.ptr,
                        ROCBLAS_DATATYPE_F32_R,
                        in_f as c_int,
                        ROCBLAS_DATATYPE_F32_R,
                        ROCBLAS_GEMM_ALGO_STANDARD,
                        0,
                        0,
                    )
                },
                "rocblas_gemm_ex(linear_transpose_bf16)",
            )
        };

        match w {
            GpuLinearWeight::Bf16(mat) => launch_gemm(mat.buf.ptr as *const c_void)?,
            GpuLinearWeight::Q4(mat) => {
                let w_bytes = out_f
                    .checked_mul(in_f)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| "linear_transpose_bf16_gpu weight byte overflow.".to_string())?;
                Self::ensure_scratch(&self.scratch_dequant_bf16, w_bytes)?;
                let w_guard = self.scratch_dequant_bf16.borrow();
                let d_w = w_guard.as_ref().unwrap();
                check_hip(
                    unsafe {
                        tc_dequant_q4_to_bf16(
                            mat.qdata_buf.ptr.cast::<u8>(),
                            mat.scales_buf.ptr.cast::<u16>(),
                            d_w.ptr.cast::<u16>(),
                            out_f as c_int,
                            in_f as c_int,
                            ptr::null_mut(),
                        )
                    },
                    "tc_dequant_q4_to_bf16(linear_transpose)",
                )?;
                launch_gemm(d_w.ptr as *const c_void)?;
            }
        }
        check_hip(
            unsafe { hipDeviceSynchronize() },
            "hipDeviceSynchronize(linear_transpose)",
        )?;
        let mut out = vec![0.0f32; num_rows * in_f];
        d_x_buf.copy_to_f32_slice(&mut out)?;
        Ok(out)
    }

    fn mlp_swiglu_chain_backward_gpu(
        &self,
        d_x_out: &[f32],
        gate_up: &[f32],
        w_down: &GpuLinearWeight,
        w_gate_up: &GpuLinearWeight,
        num_rows: usize,
    ) -> Result<Vec<f32>, String> {
        let gu_bytes = gate_up
            .len()
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "mlp_swiglu_chain_backward_gpu gate_up size overflow.".to_string())?;
        Self::ensure_scratch(&self.scratch_ce_out, gu_bytes)?;
        let gu_guard = self.scratch_ce_out.borrow();
        let gu_buf = gu_guard.as_ref().unwrap();
        gu_buf.upload_f32_slice(gate_up)?;
        self.mlp_swiglu_chain_backward_dev_gpu(
            d_x_out,
            gu_buf,
            w_down,
            w_gate_up,
            None,
            None,
            num_rows,
        )
    }

    /// Fused GPU MLP backward chain operating directly on a VRAM-resident `gate_up_dev` buffer
    /// and optional pre-dequantized BF16 `(w_down, w_gate_up)` caches (zero gate_up PCIe traffic,
    /// zero per-step Q4 dequantization!).
    #[allow(clippy::too_many_arguments)]
    fn mlp_swiglu_chain_backward_dev_gpu(
        &self,
        d_x_out: &[f32],
        gate_up_dev: &DeviceBuf,
        w_down: &GpuLinearWeight,
        w_gate_up: &GpuLinearWeight,
        cached_w_down: Option<&DeviceBuf>,
        cached_w_gate_up: Option<&DeviceBuf>,
        num_rows: usize,
    ) -> Result<Vec<f32>, String> {
        let (d, inter) = match w_down {
            GpuLinearWeight::Bf16(m) => (m.out_features, m.in_features),
            GpuLinearWeight::Q4(m) => (m.out_features, m.in_features),
        };
        let (gu_out, gu_in) = match w_gate_up {
            GpuLinearWeight::Bf16(m) => (m.out_features, m.in_features),
            GpuLinearWeight::Q4(m) => (m.out_features, m.in_features),
        };
        let two_inter = inter
            .checked_mul(2)
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu 2*inter overflow.".to_string())?;
        if gu_out != two_inter || gu_in != d {
            return Err(format!(
                "mlp_swiglu_chain_backward_dev_gpu w_gate_up shape [{gu_out}x{gu_in}] != [{two_inter}x{d}]."
            ));
        }
        let rows_d = num_rows
            .checked_mul(d)
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu rows*d overflow.".to_string())?;
        if num_rows == 0 || d_x_out.len() != rows_d {
            return Err(format!(
                "mlp_swiglu_chain_backward_dev_gpu d_x_out shape mismatch: got {}, expected {rows_d}.",
                d_x_out.len()
            ));
        }
        let need_gu_bytes = num_rows
            .checked_mul(two_inter)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu gate_up byte size overflow.".to_string())?;
        if gate_up_dev.bytes < need_gu_bytes {
            return Err(format!(
                "mlp_swiglu_chain_backward_dev_gpu gate_up_dev too small: have {} bytes, need {need_gu_bytes} bytes.",
                gate_up_dev.bytes
            ));
        }
        let need_w_down_bytes = d
            .checked_mul(inter)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu w_down byte size overflow.".to_string())?;
        if let Some(buf) = cached_w_down {
            if buf.bytes < need_w_down_bytes {
                return Err(format!(
                    "mlp_swiglu_chain_backward_dev_gpu cached_w_down too small: have {} bytes, need {need_w_down_bytes} bytes.",
                    buf.bytes
                ));
            }
        }
        let need_w_gu_bytes = two_inter
            .checked_mul(d)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu w_gate_up byte size overflow.".to_string())?;
        if let Some(buf) = cached_w_gate_up {
            if buf.bytes < need_w_gu_bytes {
                return Err(format!(
                    "mlp_swiglu_chain_backward_dev_gpu cached_w_gate_up too small: have {} bytes, need {need_w_gu_bytes} bytes.",
                    buf.bytes
                ));
            }
        }
        let d_y_bf16: Vec<u16> = d_x_out.iter().map(|&v| f32_to_bf16(v)).collect();
        let d_y_bytes = d_y_bf16
            .len()
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu d_y byte size overflow.".to_string())?;
        // Step 1 writes [num_rows, inter] f32 and step 3 reuses this buffer for [num_rows, d] f32.
        let d_act_bytes = num_rows
            .checked_mul(inter.max(d))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu d_act byte size overflow.".to_string())?;
        let d_gu_bf16_bytes = num_rows
            .checked_mul(two_inter)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu d_gu_bf16 byte size overflow.".to_string())?;
        Self::ensure_scratch(&self.scratch_in, d_y_bytes)?;
        Self::ensure_scratch(&self.scratch_out, d_act_bytes)?;
        Self::ensure_scratch(&self.scratch_ce_grad_bf16, d_gu_bf16_bytes)?;

        let in_guard = self.scratch_in.borrow();
        let d_act_guard = self.scratch_out.borrow();
        let d_gu_guard = self.scratch_ce_grad_bf16.borrow();
        let d_y_buf = in_guard.as_ref().unwrap();
        let d_act_buf = d_act_guard.as_ref().unwrap();
        let d_gu_bf16_buf = d_gu_guard.as_ref().unwrap();

        d_y_buf.upload_u16_slice(&d_y_bf16)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let run_t_gemm = |w: &GpuLinearWeight,
                          cached_bf16: Option<&DeviceBuf>,
                          in_ptr: *const c_void,
                          out_ptr: *mut c_void,
                          out_f: usize,
                          in_f: usize|
         -> Result<(), String> {
            let launch = |d_w_bf16: *const c_void| -> Result<(), String> {
                check_rocblas(
                    unsafe {
                        rocblas_gemm_ex(
                            self.handle,
                            ROCBLAS_OPERATION_NONE,
                            ROCBLAS_OPERATION_NONE,
                            in_f as c_int,
                            num_rows as c_int,
                            out_f as c_int,
                            (&alpha as *const f32).cast::<c_void>(),
                            d_w_bf16,
                            ROCBLAS_DATATYPE_BF16_R,
                            in_f as c_int,
                            in_ptr,
                            ROCBLAS_DATATYPE_BF16_R,
                            out_f as c_int,
                            (&beta as *const f32).cast::<c_void>(),
                            out_ptr as *const c_void,
                            ROCBLAS_DATATYPE_F32_R,
                            in_f as c_int,
                            out_ptr,
                            ROCBLAS_DATATYPE_F32_R,
                            in_f as c_int,
                            ROCBLAS_DATATYPE_F32_R,
                            ROCBLAS_GEMM_ALGO_STANDARD,
                            0,
                            0,
                        )
                    },
                    "rocblas_gemm_ex(mlp_swiglu_chain_bwd)",
                )
            };
            if let Some(buf) = cached_bf16 {
                return launch(buf.ptr as *const c_void);
            }
            match w {
                GpuLinearWeight::Bf16(mat) => launch(mat.buf.ptr as *const c_void),
                GpuLinearWeight::Q4(mat) => {
                    let w_bytes = out_f
                        .checked_mul(in_f)
                        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                        .ok_or_else(|| "mlp_swiglu_chain_backward_dev_gpu dequant size overflow.".to_string())?;
                    Self::ensure_scratch(&self.scratch_dequant_bf16, w_bytes)?;
                    let w_guard = self.scratch_dequant_bf16.borrow();
                    let d_w = w_guard.as_ref().unwrap();
                    check_hip(
                        unsafe {
                            tc_dequant_q4_to_bf16(
                                mat.qdata_buf.ptr.cast::<u8>(),
                                mat.scales_buf.ptr.cast::<u16>(),
                                d_w.ptr.cast::<u16>(),
                                out_f as c_int,
                                in_f as c_int,
                                ptr::null_mut(),
                            )
                        },
                        "tc_dequant_q4_to_bf16(mlp_swiglu_chain_bwd)",
                    )?;
                    launch(d_w.ptr as *const c_void)
                }
            }
        };

        // 1. d_act = d_x_out @ W_down ([num_rows, inter]) on GPU
        run_t_gemm(
            w_down,
            cached_w_down,
            d_y_buf.ptr as *const c_void,
            d_act_buf.ptr,
            d,
            inter,
        )?;
        // 2. d_gate_up_bf16 = SwiGLU_bwd(d_act, gate_up_dev) ([num_rows, 2*inter]) on GPU
        check_hip(
            unsafe {
                tc_swiglu_backward_f32_to_bf16(
                    d_act_buf.ptr.cast::<f32>(),
                    gate_up_dev.ptr.cast::<f32>(),
                    d_gu_bf16_buf.ptr.cast::<u16>(),
                    num_rows as c_int,
                    inter as c_int,
                    ptr::null_mut(),
                )
            },
            "tc_swiglu_backward_f32_to_bf16",
        )?;
        // 3. d_h_mlp = d_gate_up_bf16 @ W_gate_up ([num_rows, d]) into d_act_buf (sized for max(inter, d))
        run_t_gemm(
            w_gate_up,
            cached_w_gate_up,
            d_gu_bf16_buf.ptr as *const c_void,
            d_act_buf.ptr,
            two_inter,
            d,
        )?;
        let mut out = vec![0.0f32; rows_d];
        d_act_buf.copy_to_f32_slice(&mut out)?;
        Ok(out)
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

    /// Row-major F32 GEMM on device buffers via column-major rocBLAS (`C = A @ B + beta * C`).
    #[allow(clippy::too_many_arguments)]
    pub fn sgemm_f32_dev_ex(
        &self,
        d_a: &DeviceBuf,
        d_b: &DeviceBuf,
        d_c: &DeviceBuf,
        m: usize,
        k: usize,
        n: usize,
        beta: f32,
        ldc: usize,
    ) -> Result<(), String> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let alpha: f32 = 1.0;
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
                    ldc as c_int,
                )
            },
            "rocblas_sgemm(expert)",
        )
    }

    /// Row-major F32 GEMM on device buffers via column-major rocBLAS (stream-ordered, `beta = 0`).
    pub fn sgemm_f32_dev(
        &self,
        d_a: &DeviceBuf,
        d_b: &DeviceBuf,
        d_c: &DeviceBuf,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), String> {
        self.sgemm_f32_dev_ex(d_a, d_b, d_c, m, k, n, 0.0, n)
    }
}

impl GpuSingleSlotExpert {
    fn from_bank(bank: &GatedExpertBank) -> Result<Self, String> {
        if bank.experts.len() != 1 {
            return Err(format!(
                "GPU single-slot expert expects 1 slot, got {}.",
                bank.experts.len()
            ));
        }
        if bank.rank == 0 || bank.rank > MAX_EXPERT_RANK {
            return Err(format!(
                "GPU expert rank {} is outside 1..={MAX_EXPERT_RANK}.",
                bank.rank
            ));
        }
        let expert = &bank.experts[0];
        if expert.a.rows != bank.in_dim
            || expert.a.cols != bank.rank
            || expert.b.rows != bank.rank
            || expert.b.cols != bank.out_dim
        {
            return Err(format!(
                "GPU single-slot expert tensor shape mismatch: A=[{}x{}] B=[{}x{}], expected [{}x{}] and [{}x{}].",
                expert.a.rows, expert.a.cols, expert.b.rows, expert.b.cols,
                bank.in_dim, bank.rank, bank.rank, bank.out_dim
            ));
        }
        let d_a = DeviceBuf::from_f32_slice(&expert.a.data)?;
        let d_b = DeviceBuf::from_f32_slice(&expert.b.data)?;
        Ok(Self {
            revision: bank.revision,
            in_dim: bank.in_dim,
            out_dim: bank.out_dim,
            rank: bank.rank,
            d_a,
            d_b,
        })
    }

    fn matches(&self, bank: &GatedExpertBank) -> bool {
        self.revision == bank.revision
            && self.in_dim == bank.in_dim
            && self.out_dim == bank.out_dim
            && self.rank == bank.rank
    }

    /// `x_bf16[rows, in] @ A[in, rank] @ B[rank, out]` on `stream` (writes into `d_out`).
    fn delta_into(
        &self,
        gpu: &RocmBackend,
        d_x_bf16: &DeviceBuf,
        scratch: (&DeviceBuf, &DeviceBuf, &DeviceBuf),
        rows: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let (d_x_f32, d_hidden, d_out) = scratch;
        check_hip(
            unsafe {
                tc_cast_bf16_to_f32(
                    d_x_bf16.ptr.cast::<u16>(),
                    d_x_f32.ptr.cast::<f32>(),
                    (rows * self.in_dim) as c_int,
                    stream,
                )
            },
            "tc_cast_bf16_to_f32(expert)",
        )?;
        gpu.sgemm_f32_dev(d_x_f32, &self.d_a, d_hidden, rows, self.in_dim, self.rank)?;
        gpu.sgemm_f32_dev(d_hidden, &self.d_b, d_out, rows, self.rank, self.out_dim)
    }

    /// Accumulates `x_bf16[rows, in] @ A @ B` directly into `d_target_f32` (`beta = 1.0`,
    /// eliminating a separate `tc_add_residual_f32` launch per expert bank).
    fn accumulate_into(
        &self,
        gpu: &RocmBackend,
        d_x_bf16: &DeviceBuf,
        scratch: (&DeviceBuf, &DeviceBuf),
        target: (&DeviceBuf, usize),
        rows: usize,
        stream: *mut c_void,
    ) -> Result<(), String> {
        let (d_x_f32, d_hidden) = scratch;
        let (d_target_f32, target_stride) = target;
        check_hip(
            unsafe {
                tc_cast_bf16_to_f32(
                    d_x_bf16.ptr.cast::<u16>(),
                    d_x_f32.ptr.cast::<f32>(),
                    (rows * self.in_dim) as c_int,
                    stream,
                )
            },
            "tc_cast_bf16_to_f32(expert)",
        )?;
        gpu.sgemm_f32_dev(d_x_f32, &self.d_a, d_hidden, rows, self.in_dim, self.rank)?;
        gpu.sgemm_f32_dev_ex(
            d_hidden,
            &self.d_b,
            d_target_f32,
            rows,
            self.rank,
            self.out_dim,
            1.0,
            target_stride,
        )
    }
}
/// Test-only parity helper: runs the single-slot device fast path and returns the delta.
#[doc(hidden)]
pub fn gpu_single_slot_expert_delta_parity(
    gpu: &RocmBackend,
    bank: &GatedExpertBank,
    x: &Tensor2D,
) -> Result<Tensor2D, String> {
    let dev = GpuSingleSlotExpert::from_bank(bank)?;
    let x_bf16: Vec<u16> = x.data.iter().map(|&v| f32_to_bf16(v)).collect();
    let d_x = DeviceBuf::alloc_bytes(x_bf16.len() * 2)?;
    d_x.upload_u16_slice(&x_bf16)?;
    let d_xf32 = DeviceBuf::alloc_bytes(x.data.len() * 4)?;
    let d_hidden = DeviceBuf::alloc_bytes(x.rows * bank.rank * 4)?;
    let d_out = DeviceBuf::alloc_bytes(x.rows * bank.out_dim * 4)?;
    dev.delta_into(
        gpu,
        &d_x,
        (&d_xf32, &d_hidden, &d_out),
        x.rows,
        ptr::null_mut(),
    )?;
    check_hip(
        unsafe { hipDeviceSynchronize() },
        "hipDeviceSynchronize(expert parity)",
    )?;
    let mut out = vec![0.0f32; x.rows * bank.out_dim];
    d_out.copy_to_f32_slice(&mut out)?;
    Tensor2D::new(x.rows, bank.out_dim, out)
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

static CACHE_GEN_SEQ: AtomicU64 = AtomicU64::new(1);

/// Pre-allocated GPU-resident per-layer KV cache (`[max_seq, kv_dim]` f32 for K and V).
pub struct GpuLayerKvCache {
    cache_gen: u64,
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
            cache_gen: CACHE_GEN_SEQ.fetch_add(1, Ordering::Relaxed),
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

/// Max rows batched in a single `lm_head` projection (`8 * 128K * 4 = 4 MiB` bounded VRAM).
const LM_HEAD_BATCH_CHUNK: usize = 8;

/// Max rows batched in a single cached-BF16 training `lm_head` projection (`64 * 128K * 4 = 32 MiB`).
const LM_HEAD_TRAIN_CHUNK: usize = 64;

/// Max rows batched in a single batched argmax decode step (`d_argmax_batch` capacity).
const MAX_ARGMAX_BATCH: usize = 64;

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
    /// F32 scratch for BF16 activations entering expert GEMMs.
    d_xf32: DeviceBuf,
    /// Expert hidden `[rows x rank]` scratch.
    d_expert_hidden: DeviceBuf,
    d_last_h_bf16: DeviceBuf,
    d_logits: DeviceBuf,
    /// Bounded batched logits `[LM_HEAD_BATCH_CHUNK, vocab]` for PLD & training `lm_head` batching.
    d_logits_batch: DeviceBuf,
    d_argmax: DeviceBuf,
    /// Batched argmax indices `[MAX_ARGMAX_BATCH]` for PLD verification and batched decode.
    d_argmax_batch: DeviceBuf,
    /// Per-row sampling metadata `[MAX_ARGMAX_BATCH]` for GPU batched top-p/temperature decode.
    d_sample_temps: DeviceBuf,
    d_sample_top_ps: DeviceBuf,
    d_sample_seeds: DeviceBuf,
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
            d_xf32: DeviceBuf::alloc_bytes(rows * d.max(q_dim) * 4)?,
            d_expert_hidden: DeviceBuf::alloc_bytes(rows * MAX_EXPERT_RANK * 4)?,
            d_last_h_bf16: DeviceBuf::alloc_bytes(d * 2)?,
            d_logits: DeviceBuf::alloc_bytes(cfg.vocab_size * 4)?,
            d_logits_batch: DeviceBuf::alloc_bytes(
                cfg.vocab_size
                    .checked_mul(LM_HEAD_BATCH_CHUNK)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| "GpuWorkspace batched logits size overflow.".to_string())?,
            )?,
            d_argmax: DeviceBuf::alloc_bytes(4)?,
            d_argmax_batch: DeviceBuf::alloc_bytes(MAX_ARGMAX_BATCH * std::mem::size_of::<u32>())?,
            d_sample_temps: DeviceBuf::alloc_bytes(MAX_ARGMAX_BATCH * std::mem::size_of::<f32>())?,
            d_sample_top_ps: DeviceBuf::alloc_bytes(MAX_ARGMAX_BATCH * std::mem::size_of::<f32>())?,
            d_sample_seeds: DeviceBuf::alloc_bytes(MAX_ARGMAX_BATCH * std::mem::size_of::<u64>())?,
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
    /// Lazily built device mirrors for single-slot expert banks.
    pub gpu_experts: GpuBlockExpertCache,
}

/// Device mirrors for the three expert banks of one block.
#[derive(Default)]
pub struct GpuBlockExpertCache {
    pub q: Option<GpuSingleSlotExpert>,
    pub o: Option<GpuSingleSlotExpert>,
    pub mlp: Option<GpuSingleSlotExpert>,
}

/// Device copy of one single-slot expert used by the no-round-trip fast path.
pub struct GpuSingleSlotExpert {
    revision: u64,
    in_dim: usize,
    out_dim: usize,
    rank: usize,
    d_a: DeviceBuf,
    d_b: DeviceBuf,
}
struct ExpertDeltaDims {
    rows: usize,
    in_dim: usize,
    out_dim: usize,
}

struct ExpertDeltaTarget<'a> {
    d_in_bf16: &'a DeviceBuf,
    d_target_f32: &'a DeviceBuf,
    target_stride: usize,
    dims: ExpertDeltaDims,
}

fn bank_can_graph_decode(bank: &GatedExpertBank) -> bool {
    !bank.has_nonzero_output() || (bank.experts.len() == 1 && bank.masked_slot.is_none())
}

fn ensure_single_slot_device_mirror(
    bank: &GatedExpertBank,
    dev: &mut Option<GpuSingleSlotExpert>,
) -> Result<(), String> {
    if !bank.has_nonzero_output() {
        return Ok(());
    }
    if bank.experts.len() != 1 || bank.masked_slot.is_some() {
        return Err(
            "Single-slot GPU expert mirror requires 1 unmasked expert slot.".to_string(),
        );
    }
    let rebuild = dev.as_ref().is_none_or(|d| !d.matches(bank));
    if rebuild {
        *dev = Some(GpuSingleSlotExpert::from_bank(bank)?);
    }
    Ok(())
}

/// Stream-capture-safe single-slot GPU expert delta (zero host alloc, zero host memcpy).
fn apply_gpu_expert_delta_graphed(
    bank: &GatedExpertBank,
    dev: Option<&GpuSingleSlotExpert>,
    gpu: &RocmBackend,
    target: ExpertDeltaTarget<'_>,
    ws: &GpuWorkspace,
    stream: *mut c_void,
) -> Result<(), String> {
    if !bank.has_nonzero_output() {
        return Ok(());
    }
    let dev = dev.ok_or_else(|| {
        "GPU single-slot expert mirror missing during HIP Graph capture; call prepare_gpu_experts first."
            .to_string()
    })?;
    if !dev.matches(bank) {
        return Err(
            "GPU single-slot expert mirror stale during HIP Graph capture; call prepare_gpu_experts first."
                .to_string(),
        );
    }
    if dev.in_dim != target.dims.in_dim || dev.out_dim != target.dims.out_dim {
        return Err(format!(
            "GPU expert dims [{in}x{out}] do not match activation [{rin}x{rout}].",
            in = dev.in_dim,
            out = dev.out_dim,
            rin = target.dims.in_dim,
            rout = target.dims.out_dim
        ));
    }
    dev.accumulate_into(
        gpu,
        target.d_in_bf16,
        (&ws.d_xf32, &ws.d_expert_hidden),
        (target.d_target_f32, target.target_stride),
        target.dims.rows,
        stream,
    )
}

/// Adds one expert-bank delta to `d_target_f32`.
///
/// Single-slot unmasked banks (the trained fast path) run entirely on the GPU:
/// BF16->F32 cast, `x @ A`, `(x @ A) @ B` with rocBLAS, then a residual add.
/// A one-slot softmax gate is exactly 1.0, so no router round-trip is needed.
/// Multi-slot or masked banks keep the CPU bridge, which mirrors `bank.forward`.
fn apply_gpu_expert_delta(
    bank: &mut GatedExpertBank,
    dev: &mut Option<GpuSingleSlotExpert>,
    gpu: &RocmBackend,
    target: ExpertDeltaTarget<'_>,
    ws: &GpuWorkspace,
    stream: *mut c_void,
) -> Result<(), String> {
    if !bank.has_nonzero_output() {
        return Ok(());
    }
    if bank.experts.len() == 1 && bank.masked_slot.is_none() {
        ensure_single_slot_device_mirror(bank, dev)?;
        let dev = dev.as_ref().expect("device expert was just built");
        if dev.in_dim != target.dims.in_dim || dev.out_dim != target.dims.out_dim {
            return Err(format!(
                "GPU expert dims [{in}x{out}] do not match activation [{rin}x{rout}].",
                in = dev.in_dim,
                out = dev.out_dim,
                rin = target.dims.in_dim,
                rout = target.dims.out_dim
            ));
        }
        dev.accumulate_into(
            gpu,
            target.d_in_bf16,
            (&ws.d_xf32, &ws.d_expert_hidden),
            (target.d_target_f32, target.target_stride),
            target.dims.rows,
            stream,
        )?;
        bank.experts[0].meta.routing_hits = bank.experts[0]
            .meta
            .routing_hits
            .saturating_add(target.dims.rows as u64);
        return Ok(());
    }
    let mut raw_in = vec![0u16; target.dims.rows * target.dims.in_dim];
    target.d_in_bf16.copy_to_u16_slice(&mut raw_in)?;
    let x_f32 = Tensor2D::new(
        target.dims.rows,
        target.dims.in_dim,
        raw_in.into_iter().map(bf16_to_f32).collect(),
    )?;
    let (delta, _) = bank.forward(&CpuBackend, &x_f32)?;
    if delta.rows != target.dims.rows || delta.cols != target.dims.out_dim {
        return Err(format!(
            "GPU expert delta shape mismatch: got [{}x{}], expected [{}x{}].",
            delta.rows, delta.cols, target.dims.rows, target.dims.out_dim
        ));
    }
    ws.d_expert_delta.upload_f32_slice(&delta.data)?;
    if target.target_stride != target.dims.out_dim {
        check_hip(
            unsafe {
                tc_add_strided_f32(
                    target.d_target_f32.ptr.cast::<f32>(),
                    ws.d_expert_delta.ptr.cast::<f32>(),
                    target.dims.rows as c_int,
                    target.dims.out_dim as c_int,
                    target.target_stride as c_int,
                    stream,
                )
            },
            "tc_add_strided_f32(expert_delta)",
        )
    } else {
        check_hip(
            unsafe {
                tc_add_residual_f32(
                    target.d_target_f32.ptr.cast::<f32>(),
                    ws.d_expert_delta.ptr.cast::<f32>(),
                    (target.dims.rows * target.dims.out_dim) as c_int,
                    stream,
                )
            },
            "tc_add_residual_f32(expert_delta)",
        )
    }
}

impl GpuTransformerBlock {
    pub fn has_nonzero_experts(&self) -> bool {
        self.q_experts.has_nonzero_output()
            || self.o_experts.has_nonzero_output()
            || self.mlp_experts.has_nonzero_output()
    }

    /// True when every active expert bank on this block can execute inside a Static HIP Graph.
    pub fn can_graph_decode(&self) -> bool {
        bank_can_graph_decode(&self.q_experts)
            && bank_can_graph_decode(&self.o_experts)
            && bank_can_graph_decode(&self.mlp_experts)
    }

    fn prepare_gpu_experts(&mut self) -> Result<(), String> {
        ensure_single_slot_device_mirror(&self.q_experts, &mut self.gpu_experts.q)?;
        ensure_single_slot_device_mirror(&self.o_experts, &mut self.gpu_experts.o)?;
        ensure_single_slot_device_mirror(&self.mlp_experts, &mut self.gpu_experts.mlp)?;
        Ok(())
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
        self.forward_in_place_on_stream(
            gpu,
            (rows, start_pos),
            0,
            cache,
            ws,
            ptr::null_mut(),
            false,
            None,
        )
    }

    pub fn forward_in_place_gpu_cached(
        &mut self,
        gpu: &RocmBackend,
        rows: usize,
        start_pos: usize,
        cache: &mut GpuLayerKvCache,
        ws: &GpuWorkspace,
        cached_layer: Option<&GpuTopKLayerCache>,
    ) -> Result<(), String> {
        self.forward_in_place_on_stream(
            gpu,
            (rows, start_pos),
            0,
            cache,
            ws,
            ptr::null_mut(),
            false,
            cached_layer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_in_place_gpu_cached_mlp_from(
        &mut self,
        gpu: &RocmBackend,
        rows: usize,
        start_pos: usize,
        mlp_row_start: usize,
        cache: &mut GpuLayerKvCache,
        ws: &GpuWorkspace,
        cached_layer: Option<&GpuTopKLayerCache>,
    ) -> Result<(), String> {
        self.forward_in_place_on_stream(
            gpu,
            (rows, start_pos),
            mlp_row_start,
            cache,
            ws,
            ptr::null_mut(),
            false,
            cached_layer,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_in_place_on_stream(
        &mut self,
        gpu: &RocmBackend,
        (rows, start_pos): (usize, usize),
        mlp_row_start: usize,
        cache: &mut GpuLayerKvCache,
        ws: &GpuWorkspace,
        stream: *mut c_void,
        use_dev_pos: bool,
        cached_layer: Option<&GpuTopKLayerCache>,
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
        if use_dev_pos && !self.can_graph_decode() {
            return Err("HIP graph decode supports zero-delta or single-slot unmasked GPU experts; use the eager path.".to_string());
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

        // 2. Single fused QKV GEMM -> pre-RoPE q_experts (strided into d_qkv) -> Split + RoPE(Q,K) + KV Cache Append!
        let total_qkv = q_dim + 2 * self.num_kv_heads * self.head_dim;
        gpu.linear_dev_cached(
            ws.d_h_bf16.ptr as *const c_void,
            &self.w_qkv,
            cached_layer.and_then(|c| c.w_qkv.as_ref()),
            ws.d_qkv.ptr,
            rows,
            stream,
        )?;
        let q_target = ExpertDeltaTarget {
            d_in_bf16: &ws.d_h_bf16,
            d_target_f32: &ws.d_qkv,
            target_stride: total_qkv,
            dims: ExpertDeltaDims { rows, in_dim: d, out_dim: q_dim },
        };
        if !use_dev_pos {
            apply_gpu_expert_delta(
                &mut self.q_experts,
                &mut self.gpu_experts.q,
                gpu,
                q_target,
                ws,
                stream,
            )?;
        } else {
            apply_gpu_expert_delta_graphed(
                &self.q_experts,
                self.gpu_experts.q.as_ref(),
                gpu,
                q_target,
                ws,
                stream,
            )?;
        }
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
        gpu.linear_dev_cached(
            ws.d_attn_bf16.ptr as *const c_void,
            &self.w_o,
            cached_layer.and_then(|c| c.w_o.as_ref()),
            ws.d_o.ptr,
            rows,
            stream,
        )?;
        let o_target = ExpertDeltaTarget {
            d_in_bf16: &ws.d_attn_bf16,
            d_target_f32: &ws.d_o,
            target_stride: d,
            dims: ExpertDeltaDims { rows, in_dim: q_dim, out_dim: d },
        };
        if !use_dev_pos {
            apply_gpu_expert_delta(
                &mut self.o_experts,
                &mut self.gpu_experts.o,
                gpu,
                o_target,
                ws,
                stream,
            )?;
        } else {
            apply_gpu_expert_delta_graphed(
                &self.o_experts,
                self.gpu_experts.o.as_ref(),
                gpu,
                o_target,
                ws,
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
        //    When `mlp_row_start > 0` (final layer), only rows `mlp_row_start..rows` are computed.
        let mlp_rows = rows.saturating_sub(mlp_row_start);
        if mlp_rows == 0 {
            return Err("mlp_row_start must be < rows.".to_string());
        }
        let x_mlp_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(mlp_row_start * d) };
        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    x_mlp_ptr,
                    self.norm2_gpu.ptr.cast::<f32>(),
                    ws.d_h_bf16.ptr.cast::<u16>(),
                    mlp_rows as c_int,
                    d as c_int,
                    self.rms_norm_eps,
                    stream,
                )
            },
            "tc_rms_norm_f32_to_bf16(norm2)",
        )?;
        gpu.linear_dev_cached(
            ws.d_h_bf16.ptr as *const c_void,
            &self.w_gate_up,
            cached_layer.and_then(|c| c.w_gate_up.as_ref()),
            ws.d_gate_up.ptr,
            mlp_rows,
            stream,
        )?;
        check_hip(
            unsafe {
                tc_swiglu_fused_bf16(
                    ws.d_gate_up.ptr.cast::<f32>(),
                    ws.d_swiglu_bf16.ptr.cast::<u16>(),
                    mlp_rows as c_int,
                    inter as c_int,
                    stream,
                )
            },
            "tc_swiglu_fused_bf16",
        )?;
        gpu.linear_dev_cached(
            ws.d_swiglu_bf16.ptr as *const c_void,
            &self.w_down,
            cached_layer.and_then(|c| c.w_down.as_ref()),
            ws.d_mlp.ptr,
            mlp_rows,
            stream,
        )?;
        let mlp_target = ExpertDeltaTarget {
            d_in_bf16: &ws.d_h_bf16,
            d_target_f32: &ws.d_mlp,
            target_stride: d,
            dims: ExpertDeltaDims { rows: mlp_rows, in_dim: d, out_dim: d },
        };
        if !use_dev_pos {
            apply_gpu_expert_delta(
                &mut self.mlp_experts,
                &mut self.gpu_experts.mlp,
                gpu,
                mlp_target,
                ws,
                stream,
            )?;
        } else {
            apply_gpu_expert_delta_graphed(
                &self.mlp_experts,
                self.gpu_experts.mlp.as_ref(),
                gpu,
                mlp_target,
                ws,
                stream,
            )?;
        }
        check_hip(
            unsafe {
                tc_add_residual_f32(
                    x_mlp_ptr,
                    ws.d_mlp.ptr.cast::<f32>(),
                    (mlp_rows * d) as c_int,
                    stream,
                )
            },
            "tc_add_residual_f32(mlp)",
        )?;
        Ok(())
    }

    pub fn vram_bytes(&self) -> usize {
        let expert_bytes = [&self.gpu_experts.q, &self.gpu_experts.o, &self.gpu_experts.mlp]
            .into_iter()
            .flatten()
            .map(|e| e.d_a.vram_bytes() + e.d_b.vram_bytes())
            .sum::<usize>();
        self.w_qkv.vram_bytes()
            + self.w_o.vram_bytes()
            + self.w_gate_up.vram_bytes()
            + self.w_down.vram_bytes()
            + self.norm1_gpu.vram_bytes()
            + self.norm2_gpu.vram_bytes()
            + expert_bytes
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

    /// True when every block can execute inside a Static HIP Graph (zero experts or single-slot GPU experts).
    pub fn can_graph_decode(&self) -> bool {
        self.blocks.iter().all(|b| b.can_graph_decode())
    }

    /// Deterministic hash of every block's expert state and device mirror pointers.
    /// Changes on any expert weight update, revision bump, slot spawn/trim, or mirror reallocation.
    pub fn expert_revision_hash(&self) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        for block in &self.blocks {
            for (bank, dev) in [
                (&block.q_experts, block.gpu_experts.q.as_ref()),
                (&block.o_experts, block.gpu_experts.o.as_ref()),
                (&block.mlp_experts, block.gpu_experts.mlp.as_ref()),
            ] {
                if !bank.has_nonzero_output() {
                    mix(0);
                    continue;
                }
                mix(1);
                mix(bank.experts.len() as u64);
                mix(bank.masked_slot.map_or(u64::MAX, |s| s as u64));
                mix(bank.revision);
                if let Some(d) = dev {
                    mix(d.d_a.ptr as u64);
                    mix(d.d_b.ptr as u64);
                } else {
                    mix(0);
                }
            }
        }
        h
    }

    /// Pre-uploads every active single-slot GPU expert mirror before HIP Graph stream capture.
    pub fn prepare_gpu_experts(&mut self) -> Result<(), String> {
        for block in &mut self.blocks {
            block.prepare_gpu_experts()?;
        }
        Ok(())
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
            block.gpu_experts = GpuBlockExpertCache::default();
        }
        Ok(self.top_half_expert_slots())
    }

    /// Rank of the top-half expert banks (0 when no block/carrier exists).
    pub fn top_half_expert_rank(&self) -> usize {
        self.blocks.iter().skip(self.blocks.len() / 2).map(|b| b.q_experts.rank).max().unwrap_or(0)
    }

    /// Expands every top-half expert bank to `new_rank`, preserving each output delta exactly.
    ///
    /// Used for capacity growth: the accepted delta is embedded in the first `rank` columns/
    /// rows, new `A` columns are seeded at the slot scale and new `B` rows stay zero, so the
    /// model output at birth is bit-identical while the extra directions become trainable.
    pub fn expand_top_half_expert_rank(&mut self, new_rank: usize) -> Result<usize, String> {
        let split = self.blocks.len() / 2;
        for block in self.blocks.iter().skip(split) {
            if block.q_experts.rank > new_rank
                || block.o_experts.rank > new_rank
                || block.mlp_experts.rank > new_rank
            {
                return Err(format!(
                    "Cannot shrink a top-half expert bank to rank {new_rank}."
                ));
            }
        }
        for block in self.blocks.iter_mut().skip(split) {
            let base = (block.layer_idx as u64 + 1) * 1009;
            block.q_experts.expand_rank(new_rank, base + 1)?;
            block.o_experts.expand_rank(new_rank, base + 2)?;
            block.mlp_experts.expand_rank(new_rank, base + 3)?;
            block.gpu_experts = GpuBlockExpertCache::default();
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
            block.gpu_experts = GpuBlockExpertCache::default();
        }
        self.top_half_expert_slots()
    }

    /// Zeros every top-half expert output projection `b` (restoring exact Wave 0 zero-delta state).
    pub fn reset_top_half_experts_to_zero(&mut self) {
        let split = self.blocks.len() / 2;
        for block in self.blocks.iter_mut().skip(split) {
            for bank in [
                &mut block.q_experts,
                &mut block.o_experts,
                &mut block.mlp_experts,
            ] {
                for exp in &mut bank.experts {
                    exp.b.data.fill(0.0);
                }
                bank.bump_revision();
            }
            block.gpu_experts = GpuBlockExpertCache::default();
        }
    }

    /// Captures exact `b.data` snapshots of the active (last) slot across all top-half banks.
    pub fn snapshot_active_slot_top_half_b(&self) -> Vec<Vec<f32>> {
        let split = self.blocks.len() / 2;
        let mut snap = Vec::with_capacity((self.blocks.len() - split) * 3);
        for block in self.blocks.iter().skip(split) {
            for bank in [&block.q_experts, &block.o_experts, &block.mlp_experts] {
                if let Some(exp) = bank.experts.last() {
                    snap.push(exp.b.data.clone());
                } else {
                    snap.push(Vec::new());
                }
            }
        }
        snap
    }

    /// Restores exact `b.data` snapshots of the active (last) slot across all top-half banks
    /// (bit-exact undo without IEEE-754 cancellation drift).
    pub fn restore_active_slot_top_half_b(&mut self, snap: &[Vec<f32>]) {
        let split = self.blocks.len() / 2;
        let mut idx = 0;
        for block in self.blocks.iter_mut().skip(split) {
            for bank in [
                &mut block.q_experts,
                &mut block.o_experts,
                &mut block.mlp_experts,
            ] {
                if let (Some(exp), Some(saved)) = (bank.experts.last_mut(), snap.get(idx)) {
                    if exp.b.data.len() == saved.len() {
                        exp.b.data.copy_from_slice(saved);
                        bank.bump_revision();
                    }
                }
                idx += 1;
            }
        }
    }

    /// Exports every top-half expert bank (Q/O/MLP per layer) with wave counters.
    pub fn export_top_half_expert_banks(
        &self,
        waves: u64,
        accepted: u64,
    ) -> crate::model::expert_checkpoint::ExpertCheckpoint {
        use crate::model::expert_checkpoint::{ExpertBankKind, ExpertCheckpoint, TopHalfExpertBank};
        let split = self.blocks.len() / 2;
        let mut banks = Vec::with_capacity((self.blocks.len() - split) * 3);
        for block in self.blocks.iter().skip(split) {
            for (kind, bank) in [
                (ExpertBankKind::Q, &block.q_experts),
                (ExpertBankKind::O, &block.o_experts),
                (ExpertBankKind::Mlp, &block.mlp_experts),
            ] {
                banks.push(TopHalfExpertBank {
                    layer_idx: block.layer_idx,
                    kind,
                    bank: bank.clone(),
                });
            }
        }
        ExpertCheckpoint {
            waves,
            accepted,
            banks,
            scale: 0.0,
        }
    }

    /// Restores persisted top-half expert banks after strict shape validation.
    pub fn restore_top_half_expert_banks(
        &mut self,
        checkpoint: &crate::model::expert_checkpoint::ExpertCheckpoint,
    ) -> Result<usize, String> {
        use crate::model::expert_checkpoint::ExpertBankKind;
        let split = self.blocks.len() / 2;
        let top = &mut self.blocks[split..];
        let expected = top.len() * 3;
        if checkpoint.banks.len() != expected {
            return Err(format!(
                "Expert checkpoint has {} bank records, expected {expected} for {} top-half layers.",
                checkpoint.banks.len(),
                top.len()
            ));
        }
        for (block, records) in top.iter().zip(checkpoint.banks.as_chunks::<3>().0) {
            let expected_kinds = [ExpertBankKind::Q, ExpertBankKind::O, ExpertBankKind::Mlp];
            let current = [&block.q_experts, &block.o_experts, &block.mlp_experts];
            for ((record, kind), bank) in records.iter().zip(expected_kinds).zip(current) {
                if record.kind != kind || record.layer_idx != block.layer_idx {
                    return Err(format!(
                        "Expert checkpoint record for layer {} {:?} is out of order (got layer {} {:?}).",
                        block.layer_idx, kind, record.layer_idx, record.kind
                    ));
                }
                let restored = &record.bank;
                if restored.in_dim != bank.in_dim
                    || restored.out_dim != bank.out_dim
                    || restored.rank != bank.rank
                    || restored.top_k != bank.top_k
                {
                    return Err(format!(
                        "Expert checkpoint bank shape mismatch at layer {} {:?}: [{in}x{out} r{rank} k{k}] vs [{rin}x{rout} r{rrank} k{rk}].",
                        block.layer_idx,
                        kind,
                        in = bank.in_dim,
                        out = bank.out_dim,
                        rank = bank.rank,
                        k = bank.top_k,
                        rin = restored.in_dim,
                        rout = restored.out_dim,
                        rrank = restored.rank,
                        rk = restored.top_k
                    ));
                }
            }
        }
        for (block, records) in top.iter_mut().zip(checkpoint.banks.as_chunks::<3>().0) {
            block.q_experts = records[0].bank.clone();
            block.o_experts = records[1].bank.clone();
            block.mlp_experts = records[2].bank.clone();
            block.gpu_experts = GpuBlockExpertCache::default();
        }
        Ok(self.top_half_expert_slots())
    }

    /// Adds a deterministic Rademacher perturbation to the active (last) slot of
    /// every top-half expert bank; returns the number of touched weights.
    pub fn perturb_active_slot_top_half(&mut self, seed: u64, scale: f32) -> usize {
        self.walk_active_slot_top_half(seed, scale, false)
    }

    /// Exactly undoes [`Self::perturb_active_slot_top_half`] for the same seed.
    pub fn restore_active_slot_top_half(&mut self, seed: u64, scale: f32) -> usize {
        self.walk_active_slot_top_half(seed, scale, true)
    }

    fn walk_active_slot_top_half(&mut self, seed: u64, scale: f32, undo: bool) -> usize {
        use crate::engine::self_improve::RademacherStream;
        let split = self.blocks.len() / 2;
        let mut stream = RademacherStream::new(seed);
        let mut touched = 0usize;
        for block in self.blocks.iter_mut().skip(split) {
            for bank in [
                &mut block.q_experts,
                &mut block.o_experts,
                &mut block.mlp_experts,
            ] {
                if let Some(expert) = bank.experts.last_mut() {
                    if undo {
                        stream.undo(&mut expert.b.data, scale);
                    } else {
                        stream.apply(&mut expert.b.data, scale);
                    }
                    touched += expert.b.data.len();
                    bank.bump_revision();
                }
            }
        }
        touched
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

    fn run_layers_gpu_with_last_mlp(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        last_mlp_row_start: usize,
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

        let last_idx = self.blocks.len().saturating_sub(1);
        for (idx, (block, cache)) in self.blocks.iter_mut().zip(caches.iter_mut()).enumerate() {
            let mlp_start = if idx == last_idx { last_mlp_row_start } else { 0 };
            block.forward_in_place_gpu_cached_mlp_from(
                gpu, rows, start_pos, mlp_start, cache, ws, None,
            )?;
        }
        Ok(())
    }

    fn run_layers_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<(), String> {
        self.run_layers_gpu_with_last_mlp(gpu, token_ids, start_pos, 0, caches, ws)
    }

    fn run_layers_and_lm_head_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<(), String> {
        let rows = token_ids.len();
        self.run_layers_gpu_with_last_mlp(
            gpu,
            token_ids,
            start_pos,
            rows.saturating_sub(1),
            caches,
            ws,
        )?;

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

    /// Runs one batched forward and returns the greedy argmax of every row.
    /// Speculative verification (PLD) uses one weight pass for `1 + gamma` rows.
    pub fn forward_multi_argmax_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<u32>, String> {
        self.run_layers_gpu(gpu, token_ids, start_pos, caches, ws)?;
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let rows = token_ids.len();
        let mut argmaxes = Vec::with_capacity(rows);
        let mut chunk_ids = [0u32; LM_HEAD_BATCH_CHUNK];
        let mut row = 0;
        while row < rows {
            let chunk = (rows - row).min(LM_HEAD_BATCH_CHUNK);
            let row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(row * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        ptr::null_mut(),
                    )
                },
                "tc_rms_norm_f32_to_bf16(spec_batch)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                ws.d_logits_batch.ptr,
                chunk,
                ptr::null_mut(),
            )?;
            check_hip(
                unsafe {
                    tc_argmax_f32_rows(
                        ws.d_logits_batch.ptr.cast::<f32>(),
                        chunk as c_int,
                        vocab as c_int,
                        ws.d_argmax_batch.ptr.cast::<u32>(),
                        ptr::null_mut(),
                    )
                },
                "tc_argmax_f32_rows(spec_batch)",
            )?;
            ws.d_argmax_batch.copy_to_u32_slice(&mut chunk_ids[..chunk])?;
            for &idx in &chunk_ids[..chunk] {
                if idx == u32::MAX {
                    return Err("NaN logit detected on GPU speculative argmax.".to_string());
                }
                argmaxes.push(idx);
            }
            row += chunk;
        }
        Ok(argmaxes)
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
        if !self.can_graph_decode() {
            return Err(
                "HIP Graph capture supports zero-delta or single-slot unmasked GPU experts."
                    .to_string(),
            );
        }
        self.prepare_gpu_experts()?;
        let ws_generation = ws.generation();
        let caches_ptr = caches.as_ptr() as usize;
        let caches_len = caches.len();
        let caches_hash = GpuDecodeGraph::compute_caches_hash(caches);
        let expert_revision_hash = self.expert_revision_hash();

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
                block.forward_in_place_on_stream(
                    gpu,
                    (1, 0),
                    0,
                    cache,
                    ws,
                    stream,
                    true,
                    None,
                )?;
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
                caches_hash,
                expert_revision_hash,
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
        if !graph.matches_model(ws, caches, self) {
            return Err(
                "GpuDecodeGraph invalidated by workspace/cache reallocation or expert revision update; re-capture before launch."
                    .to_string(),
            );
        }
        for (layer_idx, c) in caches.iter().enumerate() {
            if start_pos + 1 > c.max_seq {
                return Err(format!(
                    "GPU KV cache overflow during graphed decode at layer {layer_idx}: {} > {}",
                    start_pos + 1,
                    c.max_seq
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

    /// Executes one `M=1` decode step via a captured static HIP Graph and returns the full
    /// `[vocab_size]` F32 logits (`ws.d_logits`) for fast temperature/top-p sampling (`~75 tok/s`).
    pub fn forward_decode_graphed_logits(
        &self,
        token_id: u32,
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &GpuWorkspace,
        graph: &GpuDecodeGraph,
    ) -> Result<Vec<f32>, String> {
        let _ = self.forward_decode_graphed(token_id, start_pos, caches, ws, graph)?;
        let mut logits = vec![0.0f32; self.config.vocab_size];
        ws.d_logits.copy_to_f32_slice(&mut logits)?;
        Ok(logits)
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

    /// Teacher-forced batch logits: returns `(rows, vocab, row-major logits)` for
    /// every position of the batch, used by verified-task training and KL gates.
    pub fn forward_all_logits_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        start_pos: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        if token_ids.is_empty() {
            return Err("Cannot run teacher-forced logits on empty token_ids.".to_string());
        }
        self.run_layers_gpu(gpu, token_ids, start_pos, caches, ws)?;
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let rows = token_ids.len();
        let total = rows
            .checked_mul(vocab)
            .ok_or_else(|| "Teacher-forced logits shape overflow.".to_string())?;
        let mut all = Vec::with_capacity(total);
        let mut row = 0;
        while row < rows {
            let chunk = (rows - row).min(LM_HEAD_BATCH_CHUNK);
            let row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(row * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        ptr::null_mut(),
                    )
                },
                "tc_rms_norm_f32_to_bf16(train_batch)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                ws.d_logits_batch.ptr,
                chunk,
                ptr::null_mut(),
            )?;
            let start = all.len();
            all.resize(start + chunk * vocab, 0.0);
            ws.d_logits_batch.copy_to_f32_slice(&mut all[start..])?;
            row += chunk;
        }
        Ok((rows, vocab, all))
    }

    /// Forward pass capturing the final transformer block's MLP-expert input (`h_mlp`),
    /// final residual stream (`x_out`), final RMSNorm weights, and LM-head logits for
    /// token rows `row_start..token_ids.len()`. Used for exact analytical final-layer LoRA backprop.
    pub fn forward_final_layer_activations_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        row_start: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<FinalLayerActivations, String> {
        if token_ids.is_empty() || row_start >= token_ids.len() {
            return Err("Invalid token_ids/row_start for final-layer activations.".to_string());
        }
        self.run_layers_gpu(gpu, token_ids, 0, caches, ws)?;
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let rows = token_ids.len();
        let sel_rows = rows - row_start;

        // Capture `h_mlp` (ws.d_h_bf16 from final block's norm2) BEFORE final norm overwrites it.
        let mut h_all_bf16 = vec![0u16; rows * d];
        ws.d_h_bf16.copy_to_u16_slice(&mut h_all_bf16)?;
        let h_mlp: Vec<f32> = h_all_bf16[row_start * d..]
            .iter()
            .map(|&bits| bf16_to_f32(bits))
            .collect();

        let mut x_all = vec![0.0f32; rows * d];
        ws.d_x.copy_to_f32_slice(&mut x_all)?;
        let x_out = x_all[row_start * d..].to_vec();

        let mut final_norm_w = vec![0.0f32; d];
        self.final_norm_gpu.copy_to_f32_slice(&mut final_norm_w)?;

        let mut logits = Vec::with_capacity(sel_rows * vocab);
        let mut row = row_start;
        while row < rows {
            let chunk = (rows - row).min(LM_HEAD_BATCH_CHUNK);
            let row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(row * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        ptr::null_mut(),
                    )
                },
                "tc_rms_norm_f32_to_bf16(lora_final)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                ws.d_logits_batch.ptr,
                chunk,
                ptr::null_mut(),
            )?;
            let start = logits.len();
            logits.resize(start + chunk * vocab, 0.0);
            ws.d_logits_batch.copy_to_f32_slice(&mut logits[start..])?;
            row += chunk;
        }

        Ok(FinalLayerActivations {
            rows: sel_rows,
            hidden_size: d,
            vocab_size: vocab,
            h_mlp,
            x_out,
            final_norm_w,
            logits,
        })
    }

    /// Pre-dequantizes a Q4 `lm_head_gpu` ONCE into a reusable BF16 VRAM buffer so multi-step
    /// LoRA backprop never re-dequantizes 500 MiB of Q4 weights on every trace.
    /// Returns `Ok(None)` when `lm_head_gpu` is already BF16.
    pub fn cache_lm_head_bf16_gpu(&self) -> Result<Option<DeviceBuf>, String> {
        match &self.lm_head_gpu {
            GpuLinearWeight::Bf16(_) => Ok(None),
            GpuLinearWeight::Q4(mat) => {
                let w_bytes = mat.out_features * mat.in_features * 2;
                let buf = DeviceBuf::alloc_bytes(w_bytes)?;
                check_hip(
                    unsafe {
                        tc_dequant_q4_to_bf16(
                            mat.qdata_buf.ptr.cast::<u8>(),
                            mat.scales_buf.ptr.cast::<u16>(),
                            buf.ptr.cast::<u16>(),
                            mat.out_features as c_int,
                            mat.in_features as c_int,
                            ptr::null_mut(),
                        )
                    },
                    "tc_dequant_q4_to_bf16(cache_lm_head)",
                )?;
                check_hip(unsafe { hipDeviceSynchronize() }, "hipDeviceSynchronize(cache_lm_head)")?;
                Ok(Some(buf))
            }
        }
    }

    /// Pre-dequantizes all 4 Q4 linear weights (`w_qkv`, `w_o`, `w_down`, `w_gate_up`) for
    /// trainable layers `start_layer..blocks.len()` into BF16 VRAM once per training run
    /// (eliminates 100% of Q4 dequantization in both forward and backward of trainable layers).
    pub fn cache_top_k_layer_bf16_gpu(
        &self,
        start_layer: usize,
    ) -> Result<Vec<GpuTopKLayerCache>, String> {
        let num_layers = self.blocks.len().saturating_sub(start_layer);
        let mut out = Vec::with_capacity(num_layers);
        let dequant = |w: &GpuLinearWeight| -> Result<Option<DeviceBuf>, String> {
            match w {
                GpuLinearWeight::Bf16(_) => Ok(None),
                GpuLinearWeight::Q4(mat) => {
                    let bytes = mat
                        .out_features
                        .checked_mul(mat.in_features)
                        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                        .ok_or_else(|| "cache_top_k_layer_bf16_gpu byte size overflow.".to_string())?;
                    let buf = DeviceBuf::alloc_bytes(bytes)?;
                    check_hip(
                        unsafe {
                            tc_dequant_q4_to_bf16(
                                mat.qdata_buf.ptr.cast::<u8>(),
                                mat.scales_buf.ptr.cast::<u16>(),
                                buf.ptr.cast::<u16>(),
                                mat.out_features as c_int,
                                mat.in_features as c_int,
                                ptr::null_mut(),
                            )
                        },
                        "tc_dequant_q4_to_bf16(cache_top_k_layer)",
                    )?;
                    Ok(Some(buf))
                }
            }
        };
        for li in 0..num_layers {
            let block = &self.blocks[start_layer + li];
            out.push(GpuTopKLayerCache {
                w_qkv: dequant(&block.w_qkv)?,
                w_o: dequant(&block.w_o)?,
                w_down: dequant(&block.w_down)?,
                w_gate_up: dequant(&block.w_gate_up)?,
            });
        }
        check_hip(
            unsafe { hipDeviceSynchronize() },
            "hipDeviceSynchronize(cache_top_k_layer)",
        )?;
        Ok(out)
    }

    /// Pre-dequantizes Q4 MLP weights (`w_down`, `w_gate_up`) for trainable layers `start_layer..blocks.len()`.
    #[allow(clippy::type_complexity)]
    pub fn cache_top_k_mlp_bf16_gpu(
        &self,
        start_layer: usize,
    ) -> Result<Vec<(Option<DeviceBuf>, Option<DeviceBuf>)>, String> {
        let num_layers = self.blocks.len().saturating_sub(start_layer);
        let mut out = Vec::with_capacity(num_layers);
        let dequant = |w: &GpuLinearWeight| -> Result<Option<DeviceBuf>, String> {
            match w {
                GpuLinearWeight::Bf16(_) => Ok(None),
                GpuLinearWeight::Q4(mat) => {
                    let bytes = mat
                        .out_features
                        .checked_mul(mat.in_features)
                        .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                        .ok_or_else(|| "cache_top_k_mlp_bf16_gpu byte size overflow.".to_string())?;
                    let buf = DeviceBuf::alloc_bytes(bytes)?;
                    check_hip(
                        unsafe {
                            tc_dequant_q4_to_bf16(
                                mat.qdata_buf.ptr.cast::<u8>(),
                                mat.scales_buf.ptr.cast::<u16>(),
                                buf.ptr.cast::<u16>(),
                                mat.out_features as c_int,
                                mat.in_features as c_int,
                                ptr::null_mut(),
                            )
                        },
                        "tc_dequant_q4_to_bf16(cache_top_k_mlp)",
                    )?;
                    Ok(Some(buf))
                }
            }
        };
        for li in 0..num_layers {
            let block = &self.blocks[start_layer + li];
            out.push((dequant(&block.w_down)?, dequant(&block.w_gate_up)?));
        }
        check_hip(
            unsafe { hipDeviceSynchronize() },
            "hipDeviceSynchronize(cache_top_k_mlp)",
        )?;
        Ok(out)
    }

    /// Exact batched backward projection through the LM head on GPU using an optional pre-dequantized
    /// BF16 `lm_head` cache: `d_norm_h[M, D] = d_logits[M, V] @ W_lm[V, D]`.
    pub fn lm_head_backward_rows_gpu_cached(
        &self,
        gpu: &RocmBackend,
        d_logits: &[f32],
        num_rows: usize,
        cached_lm_head_bf16: Option<&DeviceBuf>,
    ) -> Result<Vec<f32>, String> {
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        if num_rows == 0 || d_logits.len() != num_rows * vocab {
            return Err(format!(
                "lm_head_backward_rows_gpu shape mismatch: len={}, rows={num_rows}, vocab={vocab}.",
                d_logits.len()
            ));
        }
        let d_logits_bf16: Vec<u16> = d_logits.iter().map(|&v| f32_to_bf16(v)).collect();
        let d_grad_buf = DeviceBuf::alloc_bytes(d_logits_bf16.len() * std::mem::size_of::<u16>())?;
        d_grad_buf.upload_u16_slice(&d_logits_bf16)?;
        let d_out_buf = DeviceBuf::alloc_bytes(num_rows * d * std::mem::size_of::<f32>())?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let launch_gemm = |d_w_bf16: *const c_void| -> Result<(), String> {
            check_rocblas(
                unsafe {
                    rocblas_gemm_ex(
                        gpu.handle,
                        ROCBLAS_OPERATION_NONE,
                        ROCBLAS_OPERATION_NONE,
                        d as c_int,
                        num_rows as c_int,
                        vocab as c_int,
                        (&alpha as *const f32).cast::<c_void>(),
                        d_w_bf16,
                        ROCBLAS_DATATYPE_BF16_R,
                        d as c_int,
                        d_grad_buf.ptr as *const c_void,
                        ROCBLAS_DATATYPE_BF16_R,
                        vocab as c_int,
                        (&beta as *const f32).cast::<c_void>(),
                        d_out_buf.ptr as *const c_void,
                        ROCBLAS_DATATYPE_F32_R,
                        d as c_int,
                        d_out_buf.ptr,
                        ROCBLAS_DATATYPE_F32_R,
                        d as c_int,
                        ROCBLAS_DATATYPE_F32_R,
                        ROCBLAS_GEMM_ALGO_STANDARD,
                        0,
                        0,
                    )
                },
                "rocblas_gemm_ex(lm_head_backward)",
            )
        };

        if let Some(buf) = cached_lm_head_bf16 {
            let need_bytes = vocab
                .checked_mul(d)
                .and_then(|n| n.checked_mul(2))
                .ok_or_else(|| "Cached LM head byte size overflow.".to_string())?;
            if buf.bytes < need_bytes {
                return Err(format!(
                    "Cached LM head buffer too small: have {} bytes, need {need_bytes} bytes.",
                    buf.bytes
                ));
            }
            launch_gemm(buf.ptr as *const c_void)?;
        } else {
            match &self.lm_head_gpu {
                GpuLinearWeight::Bf16(mat) => launch_gemm(mat.buf.ptr as *const c_void)?,
                GpuLinearWeight::Q4(mat) => {
                    let w_bytes = mat.out_features * mat.in_features * 2;
                    RocmBackend::ensure_scratch(&gpu.scratch_dequant_bf16, w_bytes)?;
                    let w_guard = gpu.scratch_dequant_bf16.borrow();
                    let d_w = w_guard.as_ref().unwrap();
                    check_hip(
                        unsafe {
                            tc_dequant_q4_to_bf16(
                                mat.qdata_buf.ptr.cast::<u8>(),
                                mat.scales_buf.ptr.cast::<u16>(),
                                d_w.ptr.cast::<u16>(),
                                mat.out_features as c_int,
                                mat.in_features as c_int,
                                ptr::null_mut(),
                            )
                        },
                        "tc_dequant_q4_to_bf16(lm_head_backward)",
                    )?;
                    launch_gemm(d_w.ptr as *const c_void)?;
                }
            }
        }
        check_hip(unsafe { hipDeviceSynchronize() }, "hipDeviceSynchronize(lm_head_backward)")?;
        let mut out = vec![0.0f32; num_rows * d];
        d_out_buf.copy_to_f32_slice(&mut out)?;
        Ok(out)
    }

    /// Exact batched backward projection through the LM head on GPU:
    /// `d_norm_h[M, D] = d_logits[M, V] @ W_lm[V, D]` (BF16 Tensor Cores -> F32 output).
    pub fn lm_head_backward_rows_gpu(
        &self,
        gpu: &RocmBackend,
        d_logits: &[f32],
        num_rows: usize,
    ) -> Result<Vec<f32>, String> {
        self.lm_head_backward_rows_gpu_cached(gpu, d_logits, num_rows, None)
    }

    /// Snapshots `(A, B)` of the active (last) expert slot on the final layer's `mlp_experts`.
    pub fn snapshot_final_mlp_slot_ab(&self) -> Option<(Vec<f32>, Vec<f32>)> {
        let last = self.blocks.last()?;
        let exp = last.mlp_experts.experts.last()?;
        Some((exp.a.data.clone(), exp.b.data.clone()))
    }

    /// Restores `(A, B)` of the active (last) expert slot on the final layer's `mlp_experts`.
    pub fn restore_final_mlp_slot_ab(&mut self, a: &[f32], b: &[f32]) -> Result<(), String> {
        let last = self
            .blocks
            .last_mut()
            .ok_or_else(|| "Model has no transformer blocks.".to_string())?;
        let exp = last
            .mlp_experts
            .experts
            .last_mut()
            .ok_or_else(|| "Final layer has no active mlp_experts slot.".to_string())?;
        if exp.a.data.len() != a.len() || exp.b.data.len() != b.len() {
            return Err("Final layer LoRA snapshot length mismatch.".to_string());
        }
        exp.a.data.copy_from_slice(a);
        exp.b.data.copy_from_slice(b);
        last.mlp_experts.bump_revision();
        last.gpu_experts.mlp = None;
        Ok(())
    }

    /// Runs frozen layers `0..stop_layer` ONCE for a sequence and returns `x_prefix` (`[rows, d]` F32).
    /// Because layers `0..stop_layer` are frozen and each transformer block has its own independent KV
    /// cache, caching `x_prefix` makes multi-step LoRA training over layers `stop_layer..N` mathematically
    /// identical to full-model forward while skipping `(stop_layer / N)` of all layer compute!
    pub fn forward_frozen_prefix_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        stop_layer: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<f32>, String> {
        if token_ids.is_empty() {
            return Err("Cannot run frozen prefix on empty token_ids.".to_string());
        }
        if stop_layer > self.blocks.len() || caches.len() != self.blocks.len() {
            return Err(format!(
                "Invalid stop_layer={stop_layer} or cache count={} for {} blocks.",
                caches.len(),
                self.blocks.len()
            ));
        }
        let rows = token_ids.len();
        let d = self.config.hidden_size;
        ws.ensure_rows(&self.config, rows)?;

        let emb = self.embed_token_ids(token_ids)?;
        if stop_layer == 0 {
            return Ok(emb);
        }
        ws.d_x.upload_f32_slice(&emb)?;
        for idx in 0..stop_layer {
            self.blocks[idx].forward_in_place_gpu(gpu, rows, 0, &mut caches[idx], ws)?;
        }
        let mut x_prefix = vec![0.0f32; rows * d];
        ws.d_x.copy_to_f32_slice(&mut x_prefix)?;
        Ok(x_prefix)
    }

    /// Runs frozen layers `0..stop_layer` for a `(win, lose)` pair that share `shared_prefix_len`
    /// leading prompt tokens, computing the shared prompt KV cache only ONCE and continuing
    /// `lose` from `shared_prefix_len` (zero functional change, ~1.7x faster paired precompute).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_frozen_prefix_pair_gpu(
        &mut self,
        gpu: &RocmBackend,
        win_ids: &[u32],
        lose_ids: &[u32],
        shared_prefix_len: usize,
        stop_layer: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let w_prefix = self.forward_frozen_prefix_gpu(gpu, win_ids, stop_layer, caches, ws)?;
        let shared = shared_prefix_len.min(win_ids.len()).min(lose_ids.len());
        if stop_layer == 0
            || shared == 0
            || win_ids[..shared] != lose_ids[..shared]
        {
            let l_prefix =
                self.forward_frozen_prefix_gpu(gpu, lose_ids, stop_layer, caches, ws)?;
            return Ok((w_prefix, l_prefix));
        }
        let d = self.config.hidden_size;
        let l_rows = lose_ids.len();
        let mut l_prefix = vec![0.0f32; l_rows * d];
        l_prefix[..shared * d].copy_from_slice(&w_prefix[..shared * d]);
        let suffix = &lose_ids[shared..];
        if !suffix.is_empty() {
            ws.ensure_rows(&self.config, suffix.len())?;
            let emb = self.embed_token_ids(suffix)?;
            ws.d_x.upload_f32_slice(&emb)?;
            for idx in 0..stop_layer {
                caches[idx].truncate(shared);
                self.blocks[idx].forward_in_place_gpu(
                    gpu,
                    suffix.len(),
                    shared,
                    &mut caches[idx],
                    ws,
                )?;
            }
            ws.d_x.copy_to_f32_slice(&mut l_prefix[shared * d..])?;
        }
        Ok((w_prefix, l_prefix))
    }

    /// Runs ONLY trainable layers `start_layer..blocks.len()` starting from cached `x_prefix`,
    /// capturing each layer's `h_mlp` input (`row_start..rows`), final `x_out`, `final_norm_w`,
    /// and LM-head logits.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_top_k_from_prefix_gpu(
        &mut self,
        gpu: &RocmBackend,
        x_prefix: &[f32],
        rows: usize,
        row_start: usize,
        start_layer: usize,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<TopKLayerActivations, String> {
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        if rows == 0 || row_start >= rows || x_prefix.len() != rows * d {
            return Err("Invalid x_prefix/rows/row_start for top-K forward.".to_string());
        }
        if start_layer >= self.blocks.len() || caches.len() != self.blocks.len() {
            return Err(format!(
                "Invalid start_layer={start_layer} for {} blocks.",
                self.blocks.len()
            ));
        }
        ws.ensure_rows(&self.config, rows)?;
        ws.d_x.upload_f32_slice(x_prefix)?;

        let sel_rows = rows - row_start;
        let num_layers = self.blocks.len() - start_layer;
        let mut layer_indices = Vec::with_capacity(num_layers);
        let mut h_mlp_per_layer = Vec::with_capacity(num_layers);
        let mut h_all_bf16 = vec![0u16; rows * d];

        for idx in start_layer..self.blocks.len() {
            self.blocks[idx].forward_in_place_gpu(gpu, rows, 0, &mut caches[idx], ws)?;
            ws.d_h_bf16.copy_to_u16_slice(&mut h_all_bf16)?;
            let h_sel: Vec<f32> = h_all_bf16[row_start * d..]
                .iter()
                .map(|&bits| bf16_to_f32(bits))
                .collect();
            layer_indices.push(idx);
            h_mlp_per_layer.push(h_sel);
        }

        let mut x_all = vec![0.0f32; rows * d];
        ws.d_x.copy_to_f32_slice(&mut x_all)?;
        let x_out = x_all[row_start * d..].to_vec();

        let mut final_norm_w = vec![0.0f32; d];
        self.final_norm_gpu.copy_to_f32_slice(&mut final_norm_w)?;

        let mut logits = Vec::with_capacity(sel_rows * vocab);
        let mut row = row_start;
        while row < rows {
            let chunk = (rows - row).min(LM_HEAD_BATCH_CHUNK);
            let row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(row * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        ptr::null_mut(),
                    )
                },
                "tc_rms_norm_f32_to_bf16(topk_final)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                ws.d_logits_batch.ptr,
                chunk,
                ptr::null_mut(),
            )?;
            let start = logits.len();
            logits.resize(start + chunk * vocab, 0.0);
            ws.d_logits_batch.copy_to_f32_slice(&mut logits[start..])?;
            row += chunk;
        }

        Ok(TopKLayerActivations {
            layer_indices,
            h_mlp_per_layer,
            rows: sel_rows,
            hidden_size: d,
            vocab_size: vocab,
            x_out,
            final_norm_w,
            logits,
        })
    }

    /// Fused top-K forward + GPU softmax/CE NLL + LM-head backward (`d_norm_h = d_logits @ W_lm`).
    /// Keeps all `[chunk, vocab]` logits and BF16 gradients strictly in GPU VRAM (only `2 MiB`
    /// scratch per chunk) — eliminates D2H logit copies, CPU `exp()` loops, and H2D grad uploads.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_top_k_ce_backward_gpu(
        &mut self,
        gpu: &RocmBackend,
        x_prefix: &[f32],
        rows: usize,
        row_start: usize,
        targets: &[u32],
        start_layer: usize,
        cached_lm_head_bf16: Option<&DeviceBuf>,
        compute_backward: bool,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
    ) -> Result<TopKBackwardActivations, String> {
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        if rows == 0 || row_start >= rows || x_prefix.len() != rows * d {
            return Err("Invalid x_prefix/rows/row_start for top-K CE backward.".to_string());
        }
        let sel_rows = rows - row_start;
        if targets.len() != sel_rows {
            return Err(format!(
                "Target count mismatch: got {}, expected {sel_rows}.",
                targets.len()
            ));
        }
        if start_layer >= self.blocks.len() || caches.len() != self.blocks.len() {
            return Err(format!(
                "Invalid start_layer={start_layer} for {} blocks.",
                self.blocks.len()
            ));
        }
        ws.ensure_rows(&self.config, rows)?;
        ws.d_x.upload_f32_slice(x_prefix)?;

        let num_layers = self.blocks.len() - start_layer;
        let inter = self.config.intermediate_size;
        let mut layer_indices = Vec::with_capacity(num_layers);
        let mut h_mlp_per_layer = Vec::with_capacity(num_layers);
        let mut x_mid_per_layer = Vec::with_capacity(num_layers);
        let mut d_gate_up_per_layer: Vec<Option<DeviceBuf>> = Vec::with_capacity(num_layers);
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let mut h_o_per_layer = Vec::with_capacity(num_layers);
        let mut norm2_w_per_layer = Vec::with_capacity(num_layers);
        let sel_elems = sel_rows
            .checked_mul(d)
            .ok_or_else(|| "forward_top_k_ce_backward_gpu sel_rows*d overflow.".to_string())?;
        let row_start_elems = row_start
            .checked_mul(d)
            .ok_or_else(|| "forward_top_k_ce_backward_gpu row_start*d overflow.".to_string())?;
        let sel_q_elems = sel_rows
            .checked_mul(q_dim)
            .ok_or_else(|| "forward_top_k_ce_backward_gpu sel_rows*q_dim overflow.".to_string())?;
        let row_start_q_elems = row_start
            .checked_mul(q_dim)
            .ok_or_else(|| "forward_top_k_ce_backward_gpu row_start*q_dim overflow.".to_string())?;
        let mut h_sel_bf16 = if compute_backward {
            vec![0u16; sel_elems]
        } else {
            Vec::new()
        };
        let mut h_o_sel_bf16 = if compute_backward {
            vec![0u16; sel_q_elems]
        } else {
            Vec::new()
        };
        let mut x_sel = if compute_backward {
            vec![0.0f32; sel_elems]
        } else {
            Vec::new()
        };
        let mut mlp_sel = if compute_backward {
            vec![0.0f32; sel_elems]
        } else {
            Vec::new()
        };

        for idx in start_layer..self.blocks.len() {
            self.blocks[idx].forward_in_place_gpu(gpu, rows, 0, &mut caches[idx], ws)?;
            if compute_backward {
                ws.d_h_bf16.copy_offset_to_u16_slice(row_start_elems, &mut h_sel_bf16)?;
                let h_sel: Vec<f32> = h_sel_bf16.iter().map(|&bits| bf16_to_f32(bits)).collect();
                ws.d_attn_bf16
                    .copy_offset_to_u16_slice(row_start_q_elems, &mut h_o_sel_bf16)?;
                let h_o_sel: Vec<f32> = h_o_sel_bf16.iter().map(|&bits| bf16_to_f32(bits)).collect();
                layer_indices.push(idx);
                h_mlp_per_layer.push(h_sel);
                h_o_per_layer.push(h_o_sel);
                ws.d_x.copy_offset_to_f32_slice(row_start_elems, &mut x_sel)?;
                ws.d_mlp.copy_offset_to_f32_slice(row_start_elems, &mut mlp_sel)?;
                let x_mid: Vec<f32> = x_sel
                    .iter()
                    .zip(mlp_sel.iter())
                    .map(|(&xo, &m)| xo - m)
                    .collect();
                // Keep `gate_up` strictly in VRAM via fast 320 GB/s D2D copy (zero PCIe bounce!).
                let gu_bytes = sel_rows
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(inter))
                    .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                    .ok_or_else(|| "forward_top_k_ce_backward_gpu gate_up byte size overflow.".to_string())?;
                let gu_offset = row_start
                    .checked_mul(2)
                    .and_then(|n| n.checked_mul(inter))
                    .ok_or_else(|| "forward_top_k_ce_backward_gpu gate_up offset overflow.".to_string())?;
                let gu_dev = DeviceBuf::alloc_bytes(gu_bytes)?;
                let src_ptr = unsafe {
                    ws.d_gate_up
                        .ptr
                        .cast::<f32>()
                        .add(gu_offset) as *const c_void
                };
                check_hip(
                    unsafe {
                        hipMemcpy(gu_dev.ptr, src_ptr, gu_bytes, HIP_MEMCPY_DEVICE_TO_DEVICE)
                    },
                    "hipMemcpyD2D(gate_up_sel)",
                )?;
                let mut n2w = vec![0.0f32; d];
                self.blocks[idx].norm2_gpu.copy_to_f32_slice(&mut n2w)?;
                x_mid_per_layer.push(x_mid);
                d_gate_up_per_layer.push(Some(gu_dev));
                norm2_w_per_layer.push(n2w);
            }
        }

        let x_out = if compute_backward { x_sel } else { Vec::new() };
        let final_norm_w = if compute_backward {
            let mut w = vec![0.0f32; d];
            self.final_norm_gpu.copy_to_f32_slice(&mut w)?;
            w
        } else {
            Vec::new()
        };

        // Pre-resolve BF16 lm_head pointer ONCE for all chunks if backward is requested.
        let need_w_bytes = vocab
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "LM head byte size overflow.".to_string())?;
        if compute_backward {
            if let Some(buf) = cached_lm_head_bf16 {
                if buf.bytes < need_w_bytes {
                    return Err(format!(
                        "Cached LM head buffer too small: have {} bytes, need {need_w_bytes} bytes.",
                        buf.bytes
                    ));
                }
            } else if let GpuLinearWeight::Q4(mat) = &self.lm_head_gpu {
                RocmBackend::ensure_scratch(&gpu.scratch_dequant_bf16, need_w_bytes)?;
                let w_guard = gpu.scratch_dequant_bf16.borrow();
                let d_w = w_guard.as_ref().unwrap();
                check_hip(
                    unsafe {
                        tc_dequant_q4_to_bf16(
                            mat.qdata_buf.ptr.cast::<u8>(),
                            mat.scales_buf.ptr.cast::<u16>(),
                            d_w.ptr.cast::<u16>(),
                            mat.out_features as c_int,
                            mat.in_features as c_int,
                            ptr::null_mut(),
                        )
                    },
                    "tc_dequant_q4_to_bf16(fused_ce_backward)",
                )?;
            }
        }

        // Invariant: `linear_q4_dev` with `m <= 8` uses multi-row Q4 GEMM without touching `scratch_dequant_bf16`.
        const _: () = assert!(LM_HEAD_BATCH_CHUNK <= 8);
        let max_chunk = sel_rows.min(LM_HEAD_BATCH_CHUNK);
        if compute_backward {
            let grad_bytes = max_chunk
                .checked_mul(vocab)
                .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
                .ok_or_else(|| "forward_top_k_ce_backward_gpu grad scratch size overflow.".to_string())?;
            let out_bytes = sel_rows
                .checked_mul(d)
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| "forward_top_k_ce_backward_gpu out scratch size overflow.".to_string())?;
            RocmBackend::ensure_scratch(&gpu.scratch_ce_grad_bf16, grad_bytes)?;
            RocmBackend::ensure_scratch(&gpu.scratch_ce_out, out_bytes)?;
        }
        let targets_bytes = sel_rows
            .checked_mul(std::mem::size_of::<i32>())
            .ok_or_else(|| "forward_top_k_ce_backward_gpu targets scratch size overflow.".to_string())?;
        let nll_bytes = sel_rows
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "forward_top_k_ce_backward_gpu nll scratch size overflow.".to_string())?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_targets, targets_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_nll, nll_bytes)?;
        let d_grad_guard = gpu.scratch_ce_grad_bf16.borrow();
        let d_out_guard = gpu.scratch_ce_out.borrow();
        let d_targets_guard = gpu.scratch_ce_targets.borrow();
        let d_nll_guard = gpu.scratch_ce_nll.borrow();
        let d_targets = d_targets_guard.as_ref().unwrap();
        let d_nll = d_nll_guard.as_ref().unwrap();

        let mut all_targets = Vec::with_capacity(sel_rows);
        for &t in targets {
            if (t as usize) >= vocab {
                return Err(format!("Target token {t} out of bounds for vocab={vocab}."));
            }
            all_targets.push(t as i32);
        }
        d_targets.upload_i32_slice(&all_targets)?;

        let mut d_norm_h = if compute_backward {
            vec![0.0f32; sel_rows * d]
        } else {
            Vec::new()
        };
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        let mut offset = 0usize;
        while offset < sel_rows {
            let chunk = (sel_rows - offset).min(max_chunk);
            let row = row_start + offset;
            let row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(row * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        ptr::null_mut(),
                    )
                },
                "tc_rms_norm_f32_to_bf16(fused_ce)",
            )?;
            gpu.linear_dev_cached(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                cached_lm_head_bf16,
                ws.d_logits_batch.ptr,
                chunk,
                ptr::null_mut(),
            )?;
            let grad_ptr = if compute_backward {
                d_grad_guard.as_ref().unwrap().ptr.cast::<u16>()
            } else {
                ptr::null_mut()
            };
            let targets_off_ptr = unsafe { d_targets.ptr.cast::<i32>().add(offset) };
            let nll_off_ptr = unsafe { d_nll.ptr.cast::<f32>().add(offset) };
            check_hip(
                unsafe {
                    tc_cross_entropy_grad_f32_to_bf16(
                        ws.d_logits_batch.ptr.cast::<f32>(),
                        targets_off_ptr,
                        grad_ptr,
                        nll_off_ptr,
                        chunk as c_int,
                        vocab as c_int,
                        ptr::null_mut(),
                    )
                },
                "tc_cross_entropy_grad_f32_to_bf16",
            )?;
            if compute_backward {
                let d_out_buf = d_out_guard.as_ref().unwrap();
                let d_grad_buf = d_grad_guard.as_ref().unwrap();
                let d_out_off_ptr = unsafe { d_out_buf.ptr.cast::<f32>().add(offset * d) as *mut c_void };
                let w_guard = gpu.scratch_dequant_bf16.borrow();
                let d_w_ptr = if let Some(buf) = cached_lm_head_bf16 {
                    buf.ptr as *const c_void
                } else {
                    match &self.lm_head_gpu {
                        GpuLinearWeight::Bf16(mat) => mat.buf.ptr as *const c_void,
                        GpuLinearWeight::Q4(_) => w_guard.as_ref().unwrap().ptr as *const c_void,
                    }
                };
                check_rocblas(
                    unsafe {
                        rocblas_gemm_ex(
                            gpu.handle,
                            ROCBLAS_OPERATION_NONE,
                            ROCBLAS_OPERATION_NONE,
                            d as c_int,
                            chunk as c_int,
                            vocab as c_int,
                            (&alpha as *const f32).cast::<c_void>(),
                            d_w_ptr,
                            ROCBLAS_DATATYPE_BF16_R,
                            d as c_int,
                            d_grad_buf.ptr as *const c_void,
                            ROCBLAS_DATATYPE_BF16_R,
                            vocab as c_int,
                            (&beta as *const f32).cast::<c_void>(),
                            d_out_off_ptr as *const c_void,
                            ROCBLAS_DATATYPE_F32_R,
                            d as c_int,
                            d_out_off_ptr,
                            ROCBLAS_DATATYPE_F32_R,
                            d as c_int,
                            ROCBLAS_DATATYPE_F32_R,
                            ROCBLAS_GEMM_ALGO_STANDARD,
                            0,
                            0,
                        )
                    },
                    "rocblas_gemm_ex(fused_ce_lm_head_backward)",
                )?;
            }
            offset += chunk;
        }
        // Single D2H copy per trace (eliminates all per-chunk hipDeviceSynchronize() stalls!).
        if compute_backward {
            d_out_guard.as_ref().unwrap().copy_to_f32_slice(&mut d_norm_h)?;
        }
        let mut host_nll = vec![0.0f32; sel_rows];
        d_nll.copy_to_f32_slice(&mut host_nll)?;
        let nll_sum: f64 = host_nll.iter().map(|&v| v as f64).sum();

        Ok(TopKBackwardActivations {
            layer_indices,
            h_mlp_per_layer,
            h_o_per_layer,
            x_mid_per_layer,
            d_gate_up_per_layer,
            norm2_w_per_layer,
            rows: sel_rows,
            hidden_size: d,
            q_dim,
            x_out,
            final_norm_w,
            nll_sum,
            d_norm_h,
        })
    }

    /// Exact backward propagation through a transformer block's MLP + LoRA + Norm2 + Residual branch:
    /// `d_x_mid = d_x_out + rms_norm_backward(d_h_mlp, x_mid, norm2_w, eps)` where
    /// `d_h_mlp = SwiGLU_bwd(d_x_out @ W_down) @ W_gate_up + (d_x_out @ B^T) @ A^T`.
    #[allow(clippy::too_many_arguments)]
    pub fn mlp_backward_gpu(
        &self,
        gpu: &RocmBackend,
        layer_idx: usize,
        d_x_out: &[f32],
        x_mid: &[f32],
        gate_up: &[f32],
        norm2_w: &[f32],
        a_l: &[f32],
        b_l: &[f32],
        rank: usize,
        num_rows: usize,
    ) -> Result<Vec<f32>, String> {
        let block = self
            .blocks
            .get(layer_idx)
            .ok_or_else(|| format!("mlp_backward_gpu invalid layer_idx={layer_idx}."))?;
        let d = self.config.hidden_size;
        let inter = self.config.intermediate_size;
        if num_rows == 0
            || d_x_out.len() != num_rows * d
            || x_mid.len() != num_rows * d
            || gate_up.len() != num_rows * 2 * inter
            || norm2_w.len() != d
            || (rank > 0 && (a_l.len() != d * rank || b_l.len() != rank * d))
        {
            return Err("mlp_backward_gpu input shape mismatch.".to_string());
        }

        // 1-3. Fused GPU d_h_mlp = SwiGLU_bwd(d_x_out @ W_down, gate_up) @ W_gate_up + LoRA_mlp backward
        let mut d_h_mlp = gpu.mlp_swiglu_chain_backward_gpu(
            d_x_out,
            gate_up,
            &block.w_down,
            &block.w_gate_up,
            num_rows,
        )?;
        self.finish_mlp_backward_host(block, d_x_out, x_mid, norm2_w, a_l, b_l, rank, num_rows, &mut d_h_mlp)
    }

    /// Fast VRAM-resident MLP backward using GPU-resident `gate_up_dev` and optional pre-dequantized
    /// BF16 `(w_down, w_gate_up)` caches.
    #[allow(clippy::too_many_arguments)]
    pub fn mlp_backward_gpu_dev(
        &self,
        gpu: &RocmBackend,
        layer_idx: usize,
        d_x_out: &[f32],
        x_mid: &[f32],
        gate_up_dev: &DeviceBuf,
        norm2_w: &[f32],
        cached_w_down: Option<&DeviceBuf>,
        cached_w_gate_up: Option<&DeviceBuf>,
        a_l: &[f32],
        b_l: &[f32],
        rank: usize,
        num_rows: usize,
    ) -> Result<Vec<f32>, String> {
        let block = self
            .blocks
            .get(layer_idx)
            .ok_or_else(|| format!("mlp_backward_gpu_dev invalid layer_idx={layer_idx}."))?;
        let d = self.config.hidden_size;
        if num_rows == 0
            || d_x_out.len() != num_rows * d
            || x_mid.len() != num_rows * d
            || norm2_w.len() != d
            || (rank > 0 && (a_l.len() != d * rank || b_l.len() != rank * d))
        {
            return Err("mlp_backward_gpu_dev input shape mismatch.".to_string());
        }
        let mut d_h_mlp = gpu.mlp_swiglu_chain_backward_dev_gpu(
            d_x_out,
            gate_up_dev,
            &block.w_down,
            &block.w_gate_up,
            cached_w_down,
            cached_w_gate_up,
            num_rows,
        )?;
        self.finish_mlp_backward_host(block, d_x_out, x_mid, norm2_w, a_l, b_l, rank, num_rows, &mut d_h_mlp)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_mlp_backward_host(
        &self,
        block: &GpuTransformerBlock,
        d_x_out: &[f32],
        x_mid: &[f32],
        norm2_w: &[f32],
        a_l: &[f32],
        b_l: &[f32],
        rank: usize,
        num_rows: usize,
        d_h_mlp: &mut [f32],
    ) -> Result<Vec<f32>, String> {
        let d = self.config.hidden_size;
        if rank > 0 {
            let mut d_z_stack = [0.0f32; MAX_EXPERT_RANK];
            let mut d_z_heap;
            let d_z: &mut [f32] = if rank <= MAX_EXPERT_RANK {
                &mut d_z_stack[..rank]
            } else {
                d_z_heap = vec![0.0f32; rank];
                &mut d_z_heap
            };
            for r in 0..num_rows {
                let dy = &d_x_out[r * d..(r + 1) * d];
                for k in 0..rank {
                    let b_row = &b_l[k * d..(k + 1) * d];
                    let mut sum = 0.0f32;
                    for j in 0..d {
                        sum += dy[j] * b_row[j];
                    }
                    d_z[k] = sum;
                }
                let dh = &mut d_h_mlp[r * d..(r + 1) * d];
                for i in 0..d {
                    let a_row = &a_l[i * rank..(i + 1) * rank];
                    let mut acc = 0.0f32;
                    for k in 0..rank {
                        acc += a_row[k] * d_z[k];
                    }
                    dh[i] += acc;
                }
            }
        }

        // 4. Residual + Norm2 backward: d_x_mid = d_x_out + rms_norm_backward(d_h_mlp, x_mid, norm2_w, eps)
        let mut d_x_mid = d_x_out.to_vec();
        for r in 0..num_rows {
            crate::engine::lora_grad::rms_norm_backward_add_into(
                &d_h_mlp[r * d..(r + 1) * d],
                &x_mid[r * d..(r + 1) * d],
                norm2_w,
                block.rms_norm_eps,
                &mut d_x_mid[r * d..(r + 1) * d],
            )?;
        }
        Ok(d_x_mid)
    }

    /// Allocates batched KV caches `[batch_size, max_seq, kv_dim]` for all transformer layers.
    pub fn new_gpu_batched_kv_caches(
        &self,
        batch_size: usize,
        max_seq: usize,
    ) -> Result<Vec<GpuBatchedLayerKvCache>, String> {
        let kv_dim = self.config.num_key_value_heads * self.config.head_dim;
        (0..self.blocks.len())
            .map(|_| GpuBatchedLayerKvCache::allocate(batch_size, max_seq, kv_dim))
            .collect()
    }

    /// Shared input/cache/slot validation for batched GPU decode entry points.
    fn validate_batched_decode_inputs(
        &self,
        token_ids: &[u32],
        positions: &[i32],
        slot_ids: Option<&[i32]>,
        batched_caches: &[GpuBatchedLayerKvCache],
        d_slot_ids: Option<&DeviceBuf>,
        max_batch: usize,
    ) -> Result<(), String> {
        let batch = token_ids.len();
        if batch == 0 || batch > max_batch || positions.len() != batch {
            return Err(format!(
                "Invalid batched decode size: tokens={batch}, positions={}, max={max_batch}.",
                positions.len()
            ));
        }
        if let Some(sids) = slot_ids {
            if sids.len() != batch || d_slot_ids.is_none() {
                return Err("Batched decode slot_ids length/buffer mismatch.".to_string());
            }
        }
        if batched_caches.len() != self.blocks.len() {
            return Err("Batched KV cache layer count mismatch.".to_string());
        }
        for (layer_idx, (block, bcache)) in self.blocks.iter().zip(batched_caches.iter()).enumerate() {
            let expected_kv_dim = block.num_kv_heads * block.head_dim;
            if bcache.batch_size < batch {
                return Err(format!(
                    "Batched KV cache layer {layer_idx} batch_size {} < batch {batch}.",
                    bcache.batch_size
                ));
            }
            if bcache.kv_dim != expected_kv_dim {
                return Err(format!(
                    "Batched KV cache layer {layer_idx} kv_dim {} != expected {expected_kv_dim}.",
                    bcache.kv_dim
                ));
            }
            if let Some(sids) = slot_ids {
                for (row, &sid) in sids.iter().enumerate() {
                    if sid < 0 || (sid as usize) >= bcache.batch_size {
                        return Err(format!(
                            "Batched KV cache slot_id out of bounds at layer {layer_idx}, row {row}: slot_id={sid}, batch_size={}.",
                            bcache.batch_size
                        ));
                    }
                }
            }
            for (slot, &pos) in positions.iter().enumerate() {
                if pos >= 0 && (pos as usize) >= bcache.max_seq {
                    return Err(format!(
                        "Batched KV cache overflow at layer {layer_idx}, slot {slot}: pos={pos} >= max_seq={}.",
                        bcache.max_seq
                    ));
                }
            }
        }
        Ok(())
    }

    /// Steps `B` (`1..=MAX_ARGMAX_BATCH`) independent sequences forward by 1 decode token in ONE shared weight pass
    /// (hitting `tc_q4_gemm_multirow_bf16_in_f32_out` for Q4 models) and returns `B` greedy argmax IDs.
    pub fn forward_batched_decode_argmax_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        positions: &[i32],
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<u32>, String> {
        self.forward_batched_decode_argmax_slots_gpu(
            gpu,
            token_ids,
            positions,
            None,
            batched_caches,
            d_batch_pos,
            None,
            ws,
        )
    }

    /// Batched GPU decode with optional active-slot compaction (`slot_ids` maps compacted row `b`
    /// to its persistent KV-cache slot `slot_ids[b]`, eliminating compute on already-finished rows).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batched_decode_argmax_slots_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        positions: &[i32],
        slot_ids: Option<&[i32]>,
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        d_slot_ids: Option<&DeviceBuf>,
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<u32>, String> {
        self.forward_batched_decode_select_slots_gpu(
            gpu,
            token_ids,
            positions,
            slot_ids,
            batched_caches,
            d_batch_pos,
            d_slot_ids,
            None,
            ws,
        )
    }

    /// Active-compacted batched GPU decode with on-device temperature + top-p nucleus sampling
    /// for up to `B = MAX_ARGMAX_BATCH` sequences (returns only `B` `u32` IDs — zero 4 MB D2H logits!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batched_decode_sample_slots_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        positions: &[i32],
        slot_ids: Option<&[i32]>,
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        d_slot_ids: Option<&DeviceBuf>,
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<u32>, String> {
        if temps.len() != token_ids.len()
            || top_ps.len() != token_ids.len()
            || seeds.len() != token_ids.len()
        {
            return Err("Batched GPU sample parameter length mismatch.".to_string());
        }
        self.forward_batched_decode_select_slots_gpu(
            gpu,
            token_ids,
            positions,
            slot_ids,
            batched_caches,
            d_batch_pos,
            d_slot_ids,
            Some((temps, top_ps, seeds)),
            ws,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_batched_decode_select_slots_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        positions: &[i32],
        slot_ids: Option<&[i32]>,
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        d_slot_ids: Option<&DeviceBuf>,
        sample_cfg: Option<(&[f32], &[f32], &[u64])>,
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<u32>, String> {
        self.validate_batched_decode_inputs(
            token_ids,
            positions,
            slot_ids,
            batched_caches,
            d_slot_ids,
            MAX_ARGMAX_BATCH,
        )?;
        let batch = token_ids.len();
        let d = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let inter = self.config.intermediate_size;
        let vocab = self.config.vocab_size;

        ws.ensure_rows(&self.config, batch)?;
        let emb = self.embed_token_ids(token_ids)?;
        ws.d_x.upload_f32_slice(&emb)?;
        d_batch_pos.upload_i32_slice(positions)?;
        let d_slot_ptr: *const i32 = match (slot_ids, d_slot_ids) {
            (Some(sids), Some(buf)) => {
                buf.upload_i32_slice(sids)?;
                buf.ptr.cast::<i32>()
            }
            _ => ptr::null(),
        };
        let stream: HipStream = ptr::null_mut();

        for (block, bcache) in self.blocks.iter_mut().zip(batched_caches.iter()) {
            // 1. Norm1 -> QKV GEMM (multi-row Q4 reads weights ONCE for all B sequences!)
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        ws.d_x.ptr.cast::<f32>(),
                        block.norm1_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        d as c_int,
                        block.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(batched_n1)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &block.w_qkv,
                ws.d_qkv.ptr,
                batch,
                stream,
            )?;
            let q_target = ExpertDeltaTarget {
                d_in_bf16: &ws.d_h_bf16,
                d_target_f32: &ws.d_qkv,
                target_stride: q_dim + 2 * bcache.kv_dim,
                dims: ExpertDeltaDims { rows: batch, in_dim: d, out_dim: q_dim },
            };
            apply_gpu_expert_delta(
                &mut block.q_experts,
                &mut block.gpu_experts.q,
                gpu,
                q_target,
                ws,
                stream,
            )?;
            // 2. Batched SplitQKV + per-sequence RoPE + per-slot KV append
            check_hip(
                unsafe {
                    tc_split_qkv_rope_append_kv_batched(
                        ws.d_qkv.ptr.cast::<f32>(),
                        ws.d_q.ptr.cast::<f32>(),
                        bcache.k_buf.ptr.cast::<f32>(),
                        bcache.v_buf.ptr.cast::<f32>(),
                        batch as c_int,
                        bcache.max_seq as c_int,
                        block.num_q_heads as c_int,
                        block.num_kv_heads as c_int,
                        block.head_dim as c_int,
                        d_batch_pos.ptr.cast::<i32>(),
                        d_slot_ptr,
                        i32::from(block.use_rope),
                        block.rope_theta,
                        stream,
                    )
                },
                "tc_split_qkv_rope_append_kv_batched",
            )?;
            // 3. Batched GQA-SDPA -> BF16
            check_hip(
                unsafe {
                    tc_gqa_sdpa_f32_to_bf16_batched(
                        ws.d_q.ptr.cast::<f32>(),
                        bcache.k_buf.ptr.cast::<f32>(),
                        bcache.v_buf.ptr.cast::<f32>(),
                        ws.d_attn_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        bcache.max_seq as c_int,
                        d_batch_pos.ptr.cast::<i32>(),
                        d_slot_ptr,
                        block.num_q_heads as c_int,
                        block.num_kv_heads as c_int,
                        block.head_dim as c_int,
                        stream,
                    )
                },
                "tc_gqa_sdpa_f32_to_bf16_batched",
            )?;
            // 4. O projection + o_experts + residual
            gpu.linear_dev(
                ws.d_attn_bf16.ptr as *const c_void,
                &block.w_o,
                ws.d_o.ptr,
                batch,
                stream,
            )?;
            let o_target = ExpertDeltaTarget {
                d_in_bf16: &ws.d_attn_bf16,
                d_target_f32: &ws.d_o,
                target_stride: d,
                dims: ExpertDeltaDims { rows: batch, in_dim: q_dim, out_dim: d },
            };
            apply_gpu_expert_delta(
                &mut block.o_experts,
                &mut block.gpu_experts.o,
                gpu,
                o_target,
                ws,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_add_residual_f32(
                        ws.d_x.ptr.cast::<f32>(),
                        ws.d_o.ptr.cast::<f32>(),
                        (batch * d) as c_int,
                        stream,
                    )
                },
                "tc_add_residual_f32(batched_attn)",
            )?;
            // 5. Norm2 -> GateUp -> SwiGLU -> Down -> mlp_experts -> residual
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        ws.d_x.ptr.cast::<f32>(),
                        block.norm2_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        d as c_int,
                        block.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(batched_n2)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &block.w_gate_up,
                ws.d_gate_up.ptr,
                batch,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_swiglu_fused_bf16(
                        ws.d_gate_up.ptr.cast::<f32>(),
                        ws.d_swiglu_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        inter as c_int,
                        stream,
                    )
                },
                "tc_swiglu_fused_bf16(batched)",
            )?;
            gpu.linear_dev(
                ws.d_swiglu_bf16.ptr as *const c_void,
                &block.w_down,
                ws.d_mlp.ptr,
                batch,
                stream,
            )?;
            let mlp_target = ExpertDeltaTarget {
                d_in_bf16: &ws.d_h_bf16,
                d_target_f32: &ws.d_mlp,
                target_stride: d,
                dims: ExpertDeltaDims { rows: batch, in_dim: d, out_dim: d },
            };
            apply_gpu_expert_delta(
                &mut block.mlp_experts,
                &mut block.gpu_experts.mlp,
                gpu,
                mlp_target,
                ws,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_add_residual_f32(
                        ws.d_x.ptr.cast::<f32>(),
                        ws.d_mlp.ptr.cast::<f32>(),
                        (batch * d) as c_int,
                        stream,
                    )
                },
                "tc_add_residual_f32(batched_mlp)",
            )?;
        }

        // 6. Final RMSNorm -> chunked LM head (chunks of LM_HEAD_BATCH_CHUNK) -> batched row argmax
        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    ws.d_x.ptr.cast::<f32>(),
                    self.final_norm_gpu.ptr.cast::<f32>(),
                    ws.d_h_bf16.ptr.cast::<u16>(),
                    batch as c_int,
                    d as c_int,
                    self.config.rms_norm_eps,
                    stream,
                )
            },
            "tc_rms_norm_f32_to_bf16(batched_final)",
        )?;
        if let Some((temps, top_ps, seeds)) = sample_cfg {
            ws.d_sample_temps.upload_f32_slice(temps)?;
            ws.d_sample_top_ps.upload_f32_slice(top_ps)?;
            ws.d_sample_seeds.upload_u64_slice(seeds)?;
        }
        let mut out = vec![0u32; batch];
        let mut off = 0usize;
        while off < batch {
            let chunk = (batch - off).min(LM_HEAD_BATCH_CHUNK);
            let h_ptr = unsafe { ws.d_h_bf16.ptr.cast::<u16>().add(off * d) as *const c_void };
            let argmax_ptr = unsafe { ws.d_argmax_batch.ptr.cast::<u32>().add(off) };
            gpu.linear_dev(
                h_ptr,
                &self.lm_head_gpu,
                ws.d_logits_batch.ptr,
                chunk,
                stream,
            )?;
            if sample_cfg.is_some() {
                check_hip(
                    unsafe {
                        tc_sample_top_p_rows_f32(
                            ws.d_logits_batch.ptr.cast::<f32>(),
                            ws.d_sample_temps.ptr.cast::<f32>().add(off),
                            ws.d_sample_top_ps.ptr.cast::<f32>().add(off),
                            ws.d_sample_seeds.ptr.cast::<u64>().add(off),
                            argmax_ptr,
                            chunk as c_int,
                            vocab as c_int,
                            stream,
                        )
                    },
                    "tc_sample_top_p_rows_f32(batched)",
                )?;
            } else {
                check_hip(
                    unsafe {
                        tc_argmax_f32_rows(
                            ws.d_logits_batch.ptr.cast::<f32>(),
                            chunk as c_int,
                            vocab as c_int,
                            argmax_ptr,
                            stream,
                        )
                    },
                    "tc_argmax_f32_rows(batched)",
                )?;
            }
            off += chunk;
        }
        // Single D2H copy for all `batch` selected IDs (eliminates 3/4 sync stalls & 4 MB logits D2H!).
        ws.d_argmax_batch.copy_to_u32_slice(&mut out)?;
        for &id in &out {
            if id == u32::MAX {
                return Err("NaN logit detected on GPU batched decode selection.".to_string());
            }
        }
        Ok(out)
    }

    /// Active-compacted batched GPU decode returning `[batch, vocab]` f32 logits (for batched
    /// top-p/temperature sampling in `self_play.rs`, `batch <= LM_HEAD_BATCH_CHUNK`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_batched_decode_logits_slots_gpu(
        &mut self,
        gpu: &RocmBackend,
        token_ids: &[u32],
        positions: &[i32],
        slot_ids: Option<&[i32]>,
        batched_caches: &[GpuBatchedLayerKvCache],
        d_batch_pos: &DeviceBuf,
        d_slot_ids: Option<&DeviceBuf>,
        ws: &mut GpuWorkspace,
    ) -> Result<Vec<f32>, String> {
        self.validate_batched_decode_inputs(
            token_ids,
            positions,
            slot_ids,
            batched_caches,
            d_slot_ids,
            LM_HEAD_BATCH_CHUNK,
        )?;
        let batch = token_ids.len();
        let d = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let inter = self.config.intermediate_size;
        let vocab = self.config.vocab_size;

        ws.ensure_rows(&self.config, batch)?;
        let emb = self.embed_token_ids(token_ids)?;
        ws.d_x.upload_f32_slice(&emb)?;
        d_batch_pos.upload_i32_slice(positions)?;
        let d_slot_ptr: *const i32 = match (slot_ids, d_slot_ids) {
            (Some(sids), Some(buf)) => {
                buf.upload_i32_slice(sids)?;
                buf.ptr.cast::<i32>()
            }
            _ => ptr::null(),
        };
        let stream: HipStream = ptr::null_mut();

        for (block, bcache) in self.blocks.iter_mut().zip(batched_caches.iter()) {
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        ws.d_x.ptr.cast::<f32>(),
                        block.norm1_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        d as c_int,
                        block.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(batched_sample_n1)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &block.w_qkv,
                ws.d_qkv.ptr,
                batch,
                stream,
            )?;
            let q_target = ExpertDeltaTarget {
                d_in_bf16: &ws.d_h_bf16,
                d_target_f32: &ws.d_qkv,
                target_stride: q_dim + 2 * bcache.kv_dim,
                dims: ExpertDeltaDims { rows: batch, in_dim: d, out_dim: q_dim },
            };
            apply_gpu_expert_delta(
                &mut block.q_experts,
                &mut block.gpu_experts.q,
                gpu,
                q_target,
                ws,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_split_qkv_rope_append_kv_batched(
                        ws.d_qkv.ptr.cast::<f32>(),
                        ws.d_q.ptr.cast::<f32>(),
                        bcache.k_buf.ptr.cast::<f32>(),
                        bcache.v_buf.ptr.cast::<f32>(),
                        batch as c_int,
                        bcache.max_seq as c_int,
                        block.num_q_heads as c_int,
                        block.num_kv_heads as c_int,
                        block.head_dim as c_int,
                        d_batch_pos.ptr.cast::<i32>(),
                        d_slot_ptr,
                        i32::from(block.use_rope),
                        block.rope_theta,
                        stream,
                    )
                },
                "tc_split_qkv_rope_append_kv_batched(sample)",
            )?;
            check_hip(
                unsafe {
                    tc_gqa_sdpa_f32_to_bf16_batched(
                        ws.d_q.ptr.cast::<f32>(),
                        bcache.k_buf.ptr.cast::<f32>(),
                        bcache.v_buf.ptr.cast::<f32>(),
                        ws.d_attn_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        bcache.max_seq as c_int,
                        d_batch_pos.ptr.cast::<i32>(),
                        d_slot_ptr,
                        block.num_q_heads as c_int,
                        block.num_kv_heads as c_int,
                        block.head_dim as c_int,
                        stream,
                    )
                },
                "tc_gqa_sdpa_f32_to_bf16_batched(sample)",
            )?;
            gpu.linear_dev(
                ws.d_attn_bf16.ptr as *const c_void,
                &block.w_o,
                ws.d_o.ptr,
                batch,
                stream,
            )?;
            let o_target = ExpertDeltaTarget {
                d_in_bf16: &ws.d_attn_bf16,
                d_target_f32: &ws.d_o,
                target_stride: d,
                dims: ExpertDeltaDims { rows: batch, in_dim: q_dim, out_dim: d },
            };
            apply_gpu_expert_delta(
                &mut block.o_experts,
                &mut block.gpu_experts.o,
                gpu,
                o_target,
                ws,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_add_residual_f32(
                        ws.d_x.ptr.cast::<f32>(),
                        ws.d_o.ptr.cast::<f32>(),
                        (batch * d) as c_int,
                        stream,
                    )
                },
                "tc_add_residual_f32(batched_sample_o)",
            )?;
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        ws.d_x.ptr.cast::<f32>(),
                        block.norm2_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        d as c_int,
                        block.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(batched_sample_n2)",
            )?;
            gpu.linear_dev(
                ws.d_h_bf16.ptr as *const c_void,
                &block.w_gate_up,
                ws.d_gate_up.ptr,
                batch,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_swiglu_fused_bf16(
                        ws.d_gate_up.ptr.cast::<f32>(),
                        ws.d_swiglu_bf16.ptr.cast::<u16>(),
                        batch as c_int,
                        inter as c_int,
                        stream,
                    )
                },
                "tc_swiglu_fused_bf16(batched_sample)",
            )?;
            gpu.linear_dev(
                ws.d_swiglu_bf16.ptr as *const c_void,
                &block.w_down,
                ws.d_mlp.ptr,
                batch,
                stream,
            )?;
            let mlp_target = ExpertDeltaTarget {
                d_in_bf16: &ws.d_h_bf16,
                d_target_f32: &ws.d_mlp,
                target_stride: d,
                dims: ExpertDeltaDims { rows: batch, in_dim: d, out_dim: d },
            };
            apply_gpu_expert_delta(
                &mut block.mlp_experts,
                &mut block.gpu_experts.mlp,
                gpu,
                mlp_target,
                ws,
                stream,
            )?;
            check_hip(
                unsafe {
                    tc_add_residual_f32(
                        ws.d_x.ptr.cast::<f32>(),
                        ws.d_mlp.ptr.cast::<f32>(),
                        (batch * d) as c_int,
                        stream,
                    )
                },
                "tc_add_residual_f32(batched_sample_mlp)",
            )?;
        }

        check_hip(
            unsafe {
                tc_rms_norm_f32_to_bf16(
                    ws.d_x.ptr.cast::<f32>(),
                    self.final_norm_gpu.ptr.cast::<f32>(),
                    ws.d_h_bf16.ptr.cast::<u16>(),
                    batch as c_int,
                    d as c_int,
                    self.config.rms_norm_eps,
                    stream,
                )
            },
            "tc_rms_norm_f32_to_bf16(batched_sample_final)",
        )?;
        gpu.linear_dev(
            ws.d_h_bf16.ptr as *const c_void,
            &self.lm_head_gpu,
            ws.d_logits_batch.ptr,
            batch,
            stream,
        )?;
        let mut logits = vec![0.0f32; batch * vocab];
        ws.d_logits_batch.copy_to_f32_slice(&mut logits)?;
        Ok(logits)
    }

    /// Snapshots `(A, B)` of the active (last) `mlp_experts` slot across the top `top_k` layers.
    pub fn snapshot_top_k_mlp_slots_ab(&self, top_k: usize) -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
        if top_k == 0 || top_k > self.blocks.len() {
            return None;
        }
        let start = self.blocks.len() - top_k;
        let mut out = Vec::with_capacity(top_k);
        for block in &self.blocks[start..] {
            let exp = block.mlp_experts.experts.last()?;
            out.push((exp.a.data.clone(), exp.b.data.clone()));
        }
        Some(out)
    }

    /// Atomically restores `(A, B)` of the active `mlp_experts` slot across the top `top_k` layers.
    pub fn restore_top_k_mlp_slots_ab(
        &mut self,
        top_k: usize,
        snap: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<(), String> {
        if top_k == 0 || top_k > self.blocks.len() || snap.len() != top_k {
            return Err("Top-K LoRA snapshot count mismatch.".to_string());
        }
        let start = self.blocks.len() - top_k;
        for (block, (a, b)) in self.blocks[start..].iter_mut().zip(snap.iter()) {
            let exp = block
                .mlp_experts
                .experts
                .last_mut()
                .ok_or_else(|| format!("Layer {} has no active mlp_experts slot.", block.layer_idx))?;
            if exp.a.data.len() != a.len() || exp.b.data.len() != b.len() {
                return Err(format!("Layer {} LoRA snapshot length mismatch.", block.layer_idx));
            }
            exp.a.data.copy_from_slice(a);
            exp.b.data.copy_from_slice(b);
            block.mlp_experts.bump_revision();
            block.gpu_experts.mlp = None;
        }
        Ok(())
    }

    /// Snapshots `(A, B)` of the active (last) `o_experts` slot across the top `top_k` layers.
    pub fn snapshot_top_k_o_slots_ab(&self, top_k: usize) -> Option<Vec<(Vec<f32>, Vec<f32>)>> {
        if top_k == 0 || top_k > self.blocks.len() {
            return None;
        }
        let start = self.blocks.len() - top_k;
        let mut out = Vec::with_capacity(top_k);
        for block in &self.blocks[start..] {
            let exp = block.o_experts.experts.last()?;
            out.push((exp.a.data.clone(), exp.b.data.clone()));
        }
        Some(out)
    }

    /// Atomically restores `(A, B)` of the active `o_experts` slot across the top `top_k` layers.
    pub fn restore_top_k_o_slots_ab(
        &mut self,
        top_k: usize,
        snap: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<(), String> {
        if top_k == 0 || top_k > self.blocks.len() || snap.len() != top_k {
            return Err("Top-K O-proj LoRA snapshot count mismatch.".to_string());
        }
        let start = self.blocks.len() - top_k;
        for (block, (a, b)) in self.blocks[start..].iter().zip(snap.iter()) {
            let exp = block
                .o_experts
                .experts
                .last()
                .ok_or_else(|| format!("Layer {} has no active o_experts slot.", block.layer_idx))?;
            if exp.a.data.len() != a.len() || exp.b.data.len() != b.len() {
                return Err(format!("Layer {} O-proj LoRA snapshot length mismatch.", block.layer_idx));
            }
        }
        for (block, (a, b)) in self.blocks[start..].iter_mut().zip(snap.iter()) {
            let exp = block
                .o_experts
                .experts
                .last_mut()
                .ok_or_else(|| format!("Layer {} has no active o_experts slot.", block.layer_idx))?;
            if exp.a.data.len() != a.len() || exp.b.data.len() != b.len() {
                return Err(format!("Layer {} O-proj LoRA snapshot length mismatch.", block.layer_idx));
            }
            exp.a.data.copy_from_slice(a);
            exp.b.data.copy_from_slice(b);
            block.o_experts.bump_revision();
            block.gpu_experts.o = None;
        }
        Ok(())
    }

    /// Atomically validates and restores both `mlp_experts` and `o_experts` active slots across
    /// the top `top_k` layers (never leaves one bank restored and the other mutated on error).
    pub fn restore_top_k_mlp_and_o_slots_ab(
        &mut self,
        top_k: usize,
        mlp_snap: &[(Vec<f32>, Vec<f32>)],
        o_snap: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<(), String> {
        if top_k == 0
            || top_k > self.blocks.len()
            || mlp_snap.len() != top_k
            || o_snap.len() != top_k
        {
            return Err("Top-K LoRA snapshot count mismatch.".to_string());
        }
        let start = self.blocks.len() - top_k;
        for (i, block) in self.blocks[start..].iter().enumerate() {
            let m_exp = block
                .mlp_experts
                .experts
                .last()
                .ok_or_else(|| format!("Layer {} has no active mlp_experts slot.", block.layer_idx))?;
            let o_exp = block
                .o_experts
                .experts
                .last()
                .ok_or_else(|| format!("Layer {} has no active o_experts slot.", block.layer_idx))?;
            if m_exp.a.data.len() != mlp_snap[i].0.len()
                || m_exp.b.data.len() != mlp_snap[i].1.len()
                || o_exp.a.data.len() != o_snap[i].0.len()
                || o_exp.b.data.len() != o_snap[i].1.len()
            {
                return Err(format!("Layer {} LoRA snapshot length mismatch.", block.layer_idx));
            }
        }
        self.restore_top_k_mlp_slots_ab(top_k, mlp_snap)?;
        self.restore_top_k_o_slots_ab(top_k, o_snap)
    }

    /// Runs trainable layers `start_layer..blocks.len()` + fused GPU CE & `lm_head` backward
    /// storing ALL intermediate activations strictly inside a reusable `GpuTopKSeqPool`
    /// (zero per-sequence `hipMalloc`/`hipFree`, zero activation D2H/H2D copies!).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_top_k_ce_backward_pooled_gpu(
        &mut self,
        gpu: &RocmBackend,
        x_prefix: &[f32],
        x_prefix_gpu: Option<&DeviceBuf>,
        rows: usize,
        row_start: usize,
        targets: &[u32],
        targets_gpu: Option<&DeviceBuf>,
        start_layer: usize,
        cached_lm_head_bf16: Option<&DeviceBuf>,
        cached_layers: &[GpuTopKLayerCache],
        need_nll: bool,
        need_bwd: bool,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
        pool: &mut GpuTopKSeqPool,
    ) -> Result<f64, String> {
        let d = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let vocab = self.config.vocab_size;
        let inter = self.config.intermediate_size;
        let num_layers = self.blocks.len().saturating_sub(start_layer);
        if rows == 0
            || row_start >= rows
            || (x_prefix_gpu.is_none() && x_prefix.len() != rows * d)
            || num_layers == 0
            || pool.num_layers != num_layers
        {
            return Err("Invalid arguments/pool for forward_top_k_ce_backward_pooled_gpu.".to_string());
        }
        let sel_rows = rows - row_start;
        if targets.len() != sel_rows || sel_rows > pool.max_sel_rows {
            return Err(format!(
                "forward_top_k_ce_backward_pooled_gpu sel_rows={sel_rows} exceeds pool max={} or targets={}.",
                pool.max_sel_rows,
                targets.len()
            ));
        }

        let stream: HipStream = ptr::null_mut();
        ws.ensure_rows(&self.config, rows)?;
        if let Some(d_pre) = x_prefix_gpu {
            let pre_bytes = rows
                .checked_mul(d)
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| "pooled forward x_prefix bytes overflow.".to_string())?;
            ws.d_x.copy_from_device_async(d_pre, pre_bytes, stream)?;
        } else {
            ws.d_x.upload_f32_slice(x_prefix)?;
        }

        let sel_elems = sel_rows
            .checked_mul(d)
            .ok_or_else(|| "pooled forward sel_rows*d overflow.".to_string())?;
        let row_start_elems = row_start
            .checked_mul(d)
            .ok_or_else(|| "pooled forward row_start*d overflow.".to_string())?;
        let sel_q_elems = sel_rows
            .checked_mul(q_dim)
            .ok_or_else(|| "pooled forward sel_rows*q_dim overflow.".to_string())?;
        let row_start_q_elems = row_start
            .checked_mul(q_dim)
            .ok_or_else(|| "pooled forward row_start*q_dim overflow.".to_string())?;
        let gu_bytes = sel_rows
            .checked_mul(2)
            .and_then(|n| n.checked_mul(inter))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "pooled forward gate_up bytes overflow.".to_string())?;
        let gu_offset = row_start
            .checked_mul(2)
            .and_then(|n| n.checked_mul(inter))
            .ok_or_else(|| "pooled forward gate_up offset overflow.".to_string())?;

        let last_block_idx = self.blocks.len() - 1;
        for (li, idx) in (start_layer..self.blocks.len()).enumerate() {
            let is_last = idx == last_block_idx;
            let mlp_start = if is_last { row_start } else { 0 };
            self.blocks[idx].forward_in_place_gpu_cached_mlp_from(
                gpu,
                rows,
                0,
                mlp_start,
                &mut caches[idx],
                ws,
                cached_layers.get(li),
            )?;
            if need_bwd {
                let h_mlp_offset = if is_last { 0 } else { row_start_elems };
                check_hip(
                    unsafe {
                        tc_bf16_to_f32_offset(
                            ws.d_h_bf16.ptr.cast::<u16>(),
                            pool.d_h_mlp[li].ptr.cast::<f32>(),
                            h_mlp_offset,
                            sel_elems as c_int,
                            stream,
                        )
                    },
                    "tc_bf16_to_f32_offset(h_mlp)",
                )?;
                check_hip(
                    unsafe {
                        tc_bf16_to_f32_offset(
                            ws.d_attn_bf16.ptr.cast::<u16>(),
                            pool.d_h_o[li].ptr.cast::<f32>(),
                            row_start_q_elems,
                            sel_q_elems as c_int,
                            stream,
                        )
                    },
                    "tc_bf16_to_f32_offset(h_o)",
                )?;
                let (x_sub_ptr, mlp_sub_ptr, sub_off) = if is_last {
                    (
                        unsafe { ws.d_x.ptr.cast::<f32>().add(row_start_elems) },
                        ws.d_mlp.ptr.cast::<f32>(),
                        0usize,
                    )
                } else {
                    (
                        ws.d_x.ptr.cast::<f32>(),
                        ws.d_mlp.ptr.cast::<f32>(),
                        row_start_elems,
                    )
                };
                check_hip(
                    unsafe {
                        tc_sub_f32_offset(
                            x_sub_ptr,
                            mlp_sub_ptr,
                            pool.d_x_mid[li].ptr.cast::<f32>(),
                            sub_off,
                            sel_elems as c_int,
                            stream,
                        )
                    },
                    "tc_sub_f32_offset(x_mid)",
                )?;
                let src_gu = if is_last {
                    ws.d_gate_up.ptr as *const c_void
                } else {
                    unsafe { ws.d_gate_up.ptr.cast::<f32>().add(gu_offset) as *const c_void }
                };
                check_hip(
                    unsafe {
                        hipMemcpyAsync(
                            pool.d_gate_up[li].ptr,
                            src_gu,
                            gu_bytes,
                            HIP_MEMCPY_DEVICE_TO_DEVICE,
                            stream,
                        )
                    },
                    "hipMemcpyAsyncD2D(pool_gate_up)",
                )?;
            }
        }

        // Copy final `x_out` answer slice D2D into `pool.d_x_out`.
        if need_bwd {
            let x_out_bytes = sel_elems
                .checked_mul(std::mem::size_of::<f32>())
                .ok_or_else(|| "pooled forward x_out bytes overflow.".to_string())?;
            let src_xout = unsafe { ws.d_x.ptr.cast::<f32>().add(row_start_elems) as *const c_void };
            check_hip(
                unsafe {
                    hipMemcpyAsync(
                        pool.d_x_out.ptr,
                        src_xout,
                        x_out_bytes,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        stream,
                    )
                },
                "hipMemcpyAsyncD2D(pool_x_out)",
            )?;
        }

        // Pre-resolve BF16 lm_head once across chunks.
        let need_w_bytes = vocab
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "LM head byte size overflow.".to_string())?;
        if let Some(buf) = cached_lm_head_bf16 {
            if buf.bytes < need_w_bytes {
                return Err("Cached LM head buffer too small.".to_string());
            }
        } else if let GpuLinearWeight::Q4(mat) = &self.lm_head_gpu {
            RocmBackend::ensure_scratch(&gpu.scratch_dequant_bf16, need_w_bytes)?;
            let w_guard = gpu.scratch_dequant_bf16.borrow();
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
                "tc_dequant_q4_to_bf16(pooled_ce_bwd)",
            )?;
        }

        const _: () = assert!(LM_HEAD_BATCH_CHUNK <= 8);
        let max_chunk = if cached_lm_head_bf16.is_some() {
            sel_rows.min(LM_HEAD_TRAIN_CHUNK)
        } else {
            sel_rows.min(LM_HEAD_BATCH_CHUNK)
        };
        let d_logits_ptr = if cached_lm_head_bf16.is_some() {
            pool.d_logits_chunk.ptr
        } else {
            ws.d_logits_batch.ptr
        };
        let grad_bytes = max_chunk
            .checked_mul(vocab)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| "pooled ce grad scratch overflow.".to_string())?;
        let targets_bytes = sel_rows
            .checked_mul(std::mem::size_of::<i32>())
            .ok_or_else(|| "pooled ce targets scratch overflow.".to_string())?;
        let nll_bytes = sel_rows
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| "pooled ce nll scratch overflow.".to_string())?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_grad_bf16, grad_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_targets, targets_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_nll, nll_bytes)?;

        let d_grad_guard = gpu.scratch_ce_grad_bf16.borrow();
        let d_targets_guard = gpu.scratch_ce_targets.borrow();
        let d_nll_guard = gpu.scratch_ce_nll.borrow();
        let d_nll = d_nll_guard.as_ref().unwrap();

        for &t in targets {
            if (t as usize) >= vocab {
                return Err(format!("Target token {t} out of bounds for vocab={vocab}."));
            }
        }
        let d_targets_ptr: *const i32 = if let Some(d_tgt) = targets_gpu {
            if d_tgt.bytes < targets_bytes {
                return Err("Cached targets GPU buffer too small.".to_string());
            }
            d_tgt.ptr.cast::<i32>()
        } else {
            let d_targets = d_targets_guard.as_ref().unwrap();
            let mut all_targets = Vec::with_capacity(sel_rows);
            for &t in targets {
                if (t as usize) >= vocab {
                    return Err(format!("Target token {t} out of bounds for vocab={vocab}."));
                }
                all_targets.push(t as i32);
            }
            d_targets.upload_i32_slice(&all_targets)?;
            d_targets.ptr.cast::<i32>()
        };

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let mut offset = 0usize;
        while offset < sel_rows {
            let chunk = (sel_rows - offset).min(max_chunk);
            let row = row_start + offset;
            let row_ptr = unsafe { ws.d_x.ptr.cast::<f32>().add(row * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(pooled_ce)",
            )?;
            gpu.linear_dev_cached(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                cached_lm_head_bf16,
                d_logits_ptr,
                chunk,
                stream,
            )?;
            let d_grad_bf16 = d_grad_guard.as_ref().unwrap();
            check_hip(
                unsafe {
                    tc_cross_entropy_grad_f32_to_bf16(
                        d_logits_ptr.cast::<f32>(),
                        d_targets_ptr.add(offset),
                        d_grad_bf16.ptr.cast::<u16>(),
                        d_nll.ptr.cast::<f32>().add(offset),
                        chunk as c_int,
                        vocab as c_int,
                        stream,
                    )
                },
                "tc_cross_entropy_grad_f32_to_bf16(pooled)",
            )?;
            if need_bwd {
                let d_w_guard = gpu.scratch_dequant_bf16.borrow();
                let d_w_ptr: *const c_void = if let Some(buf) = cached_lm_head_bf16 {
                    buf.ptr as *const c_void
                } else {
                    match &self.lm_head_gpu {
                        GpuLinearWeight::Bf16(mat) => mat.buf.ptr as *const c_void,
                        GpuLinearWeight::Q4(_) => d_w_guard.as_ref().unwrap().ptr as *const c_void,
                    }
                };
                let out_ptr = unsafe { pool.d_norm_h.ptr.cast::<f32>().add(offset * d) as *mut c_void };
                check_rocblas(
                    unsafe {
                        rocblas_gemm_ex(
                            gpu.handle,
                            ROCBLAS_OPERATION_NONE,
                            ROCBLAS_OPERATION_NONE,
                            d as c_int,
                            chunk as c_int,
                            vocab as c_int,
                            (&alpha as *const f32).cast::<c_void>(),
                            d_w_ptr,
                            ROCBLAS_DATATYPE_BF16_R,
                            d as c_int,
                            d_grad_bf16.ptr as *const c_void,
                            ROCBLAS_DATATYPE_BF16_R,
                            vocab as c_int,
                            (&beta as *const f32).cast::<c_void>(),
                            out_ptr as *const c_void,
                            ROCBLAS_DATATYPE_F32_R,
                            d as c_int,
                            out_ptr,
                            ROCBLAS_DATATYPE_F32_R,
                            d as c_int,
                            ROCBLAS_DATATYPE_F32_R,
                            ROCBLAS_GEMM_ALGO_STANDARD,
                            0,
                            0,
                        )
                    },
                    "rocblas_gemm_ex(pooled_ce_lm_head_bwd)",
                )?;
            }
            offset += chunk;
        }
        pool.sel_rows = sel_rows;
        if need_nll {
            let mut host_nll = vec![0.0f32; sel_rows];
            d_nll.copy_to_f32_slice(&mut host_nll)?;
            Ok(host_nll.iter().map(|&v| v as f64).sum())
        } else {
            Ok(0.0)
        }
    }

    /// Runs trainable layers `start_layer..blocks.len()` for one sequence and appends its
    /// `sel_rows = rows - row_start` answer activations into `pool` starting at `pool.sel_rows`.
    /// Returns the starting row offset inside `pool`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_top_k_append_pool_gpu(
        &mut self,
        gpu: &RocmBackend,
        x_prefix: &[f32],
        x_prefix_gpu: Option<&DeviceBuf>,
        rows: usize,
        row_start: usize,
        start_layer: usize,
        cached_layers: &[GpuTopKLayerCache],
        need_bwd: bool,
        caches: &mut [GpuLayerKvCache],
        ws: &mut GpuWorkspace,
        pool: &mut GpuTopKSeqPool,
    ) -> Result<usize, String> {
        let d = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let inter = self.config.intermediate_size;
        let num_layers = self.blocks.len().saturating_sub(start_layer);
        if rows == 0
            || row_start >= rows
            || (x_prefix_gpu.is_none() && x_prefix.len() != rows * d)
            || num_layers == 0
            || pool.num_layers != num_layers
        {
            return Err("Invalid arguments/pool for forward_top_k_append_pool_gpu.".to_string());
        }
        let sel_rows = rows - row_start;
        let pack_off = pool.sel_rows;
        if pack_off.saturating_add(sel_rows) > pool.max_sel_rows {
            return Err(format!(
                "forward_top_k_append_pool_gpu overflow: {} + {} > max_sel_rows={}.",
                pack_off, sel_rows, pool.max_sel_rows
            ));
        }

        let stream: HipStream = ptr::null_mut();
        ws.ensure_rows(&self.config, rows)?;
        if let Some(d_pre) = x_prefix_gpu {
            let pre_bytes = rows
                .checked_mul(d)
                .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
                .ok_or_else(|| "packed forward x_prefix bytes overflow.".to_string())?;
            ws.d_x.copy_from_device_async(d_pre, pre_bytes, stream)?;
        } else {
            ws.d_x.upload_f32_slice(x_prefix)?;
        }

        let sel_elems = sel_rows * d;
        let row_start_elems = row_start * d;
        let pack_d_elems = pack_off * d;
        let sel_q_elems = sel_rows * q_dim;
        let row_start_q_elems = row_start * q_dim;
        let pack_q_elems = pack_off * q_dim;
        let gu_bytes = sel_rows * 2 * inter * std::mem::size_of::<f32>();
        let gu_offset = row_start * 2 * inter;
        let pack_gu_elems = pack_off * 2 * inter;

        let last_block_idx = self.blocks.len() - 1;
        for (li, idx) in (start_layer..self.blocks.len()).enumerate() {
            let is_last = idx == last_block_idx;
            let mlp_start = if is_last { row_start } else { 0 };
            self.blocks[idx].forward_in_place_gpu_cached_mlp_from(
                gpu,
                rows,
                0,
                mlp_start,
                &mut caches[idx],
                ws,
                cached_layers.get(li),
            )?;
            if need_bwd {
                let h_mlp_offset = if is_last { 0 } else { row_start_elems };
                check_hip(
                    unsafe {
                        tc_bf16_to_f32_offset(
                            ws.d_h_bf16.ptr.cast::<u16>(),
                            pool.d_h_mlp[li].ptr.cast::<f32>().add(pack_d_elems),
                            h_mlp_offset,
                            sel_elems as c_int,
                            stream,
                        )
                    },
                    "tc_bf16_to_f32_offset(pack_h_mlp)",
                )?;
                check_hip(
                    unsafe {
                        tc_bf16_to_f32_offset(
                            ws.d_attn_bf16.ptr.cast::<u16>(),
                            pool.d_h_o[li].ptr.cast::<f32>().add(pack_q_elems),
                            row_start_q_elems,
                            sel_q_elems as c_int,
                            stream,
                        )
                    },
                    "tc_bf16_to_f32_offset(pack_h_o)",
                )?;
                let (x_sub_ptr, mlp_sub_ptr, sub_off) = if is_last {
                    (
                        unsafe { ws.d_x.ptr.cast::<f32>().add(row_start_elems) },
                        ws.d_mlp.ptr.cast::<f32>(),
                        0usize,
                    )
                } else {
                    (
                        ws.d_x.ptr.cast::<f32>(),
                        ws.d_mlp.ptr.cast::<f32>(),
                        row_start_elems,
                    )
                };
                check_hip(
                    unsafe {
                        tc_sub_f32_offset(
                            x_sub_ptr,
                            mlp_sub_ptr,
                            pool.d_x_mid[li].ptr.cast::<f32>().add(pack_d_elems),
                            sub_off,
                            sel_elems as c_int,
                            stream,
                        )
                    },
                    "tc_sub_f32_offset(pack_x_mid)",
                )?;
                let src_gu = if is_last {
                    ws.d_gate_up.ptr as *const c_void
                } else {
                    unsafe { ws.d_gate_up.ptr.cast::<f32>().add(gu_offset) as *const c_void }
                };
                let dst_gu = unsafe { pool.d_gate_up[li].ptr.cast::<f32>().add(pack_gu_elems) as *mut c_void };
                check_hip(
                    unsafe {
                        hipMemcpyAsync(dst_gu, src_gu, gu_bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, stream)
                    },
                    "hipMemcpyAsyncD2D(pack_gate_up)",
                )?;
            }
        }

        // Always copy final `x_out` answer slice D2D into `pool.d_x_out[pack_off..]` for packed `lm_head`.
        let x_out_bytes = sel_elems * std::mem::size_of::<f32>();
        let src_xout = unsafe { ws.d_x.ptr.cast::<f32>().add(row_start_elems) as *const c_void };
        let dst_xout = unsafe { pool.d_x_out.ptr.cast::<f32>().add(pack_d_elems) as *mut c_void };
        check_hip(
            unsafe {
                hipMemcpyAsync(dst_xout, src_xout, x_out_bytes, HIP_MEMCPY_DEVICE_TO_DEVICE, stream)
            },
            "hipMemcpyAsyncD2D(pack_x_out)",
        )?;
        pool.sel_rows = pack_off + sel_rows;
        Ok(pack_off)
    }

    /// Runs `final_norm -> lm_head -> CE -> (optional) lm_head backward` ONCE over all
    /// `pool.sel_rows` packed answer tokens across multiple sequences!
    #[allow(clippy::too_many_arguments)]
    pub fn run_packed_lm_head_ce_backward_gpu(
        &self,
        gpu: &RocmBackend,
        targets: &[u32],
        cached_lm_head_bf16: Option<&DeviceBuf>,
        need_nll: bool,
        need_bwd: bool,
        ws: &mut GpuWorkspace,
        pool: &GpuTopKSeqPool,
    ) -> Result<Vec<f32>, String> {
        let sel_rows = pool.sel_rows;
        if sel_rows == 0 || targets.len() != sel_rows {
            return Err(format!(
                "run_packed_lm_head_ce_backward_gpu mismatch: sel_rows={sel_rows}, targets={}.",
                targets.len()
            ));
        }
        let d = self.config.hidden_size;
        let vocab = self.config.vocab_size;
        let stream: HipStream = ptr::null_mut();

        let need_w_bytes = vocab
            .checked_mul(d)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| "LM head byte size overflow.".to_string())?;
        if let Some(buf) = cached_lm_head_bf16 {
            if buf.bytes < need_w_bytes {
                return Err("Cached LM head buffer too small.".to_string());
            }
        } else if let GpuLinearWeight::Q4(mat) = &self.lm_head_gpu {
            RocmBackend::ensure_scratch(&gpu.scratch_dequant_bf16, need_w_bytes)?;
            let w_guard = gpu.scratch_dequant_bf16.borrow();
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
                "tc_dequant_q4_to_bf16(packed_ce_bwd)",
            )?;
        }

        let max_chunk = if cached_lm_head_bf16.is_some() {
            sel_rows.min(LM_HEAD_TRAIN_CHUNK)
        } else {
            sel_rows.min(LM_HEAD_BATCH_CHUNK)
        };
        ws.ensure_rows(&self.config, max_chunk)?;
        let d_logits_ptr = if cached_lm_head_bf16.is_some() {
            pool.d_logits_chunk.ptr
        } else {
            ws.d_logits_batch.ptr
        };
        let grad_bytes = max_chunk * vocab * std::mem::size_of::<u16>();
        let targets_bytes = sel_rows * std::mem::size_of::<i32>();
        let nll_bytes = sel_rows * std::mem::size_of::<f32>();
        RocmBackend::ensure_scratch(&gpu.scratch_ce_grad_bf16, grad_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_targets, targets_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_nll, nll_bytes)?;

        let d_grad_guard = gpu.scratch_ce_grad_bf16.borrow();
        let d_targets_guard = gpu.scratch_ce_targets.borrow();
        let d_nll_guard = gpu.scratch_ce_nll.borrow();
        let d_targets = d_targets_guard.as_ref().unwrap();
        let d_nll = d_nll_guard.as_ref().unwrap();

        let mut all_targets = Vec::with_capacity(sel_rows);
        for &t in targets {
            if (t as usize) >= vocab {
                return Err(format!("Target token {t} out of bounds for vocab={vocab}."));
            }
            all_targets.push(t as i32);
        }
        d_targets.upload_i32_slice(&all_targets)?;

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let mut offset = 0usize;
        while offset < sel_rows {
            let chunk = (sel_rows - offset).min(max_chunk);
            let row_ptr = unsafe { pool.d_x_out.ptr.cast::<f32>().add(offset * d) };
            check_hip(
                unsafe {
                    tc_rms_norm_f32_to_bf16(
                        row_ptr,
                        self.final_norm_gpu.ptr.cast::<f32>(),
                        ws.d_h_bf16.ptr.cast::<u16>(),
                        chunk as c_int,
                        d as c_int,
                        self.config.rms_norm_eps,
                        stream,
                    )
                },
                "tc_rms_norm_f32_to_bf16(packed_ce)",
            )?;
            gpu.linear_dev_cached(
                ws.d_h_bf16.ptr as *const c_void,
                &self.lm_head_gpu,
                cached_lm_head_bf16,
                d_logits_ptr,
                chunk,
                stream,
            )?;
            let d_grad_bf16 = d_grad_guard.as_ref().unwrap();
            check_hip(
                unsafe {
                    tc_cross_entropy_grad_f32_to_bf16(
                        d_logits_ptr.cast::<f32>(),
                        d_targets.ptr.cast::<i32>().add(offset),
                        d_grad_bf16.ptr.cast::<u16>(),
                        d_nll.ptr.cast::<f32>().add(offset),
                        chunk as c_int,
                        vocab as c_int,
                        stream,
                    )
                },
                "tc_cross_entropy_grad_f32_to_bf16(packed)",
            )?;
            if need_bwd {
                let d_w_guard = gpu.scratch_dequant_bf16.borrow();
                let d_w_ptr: *const c_void = if let Some(buf) = cached_lm_head_bf16 {
                    buf.ptr as *const c_void
                } else {
                    match &self.lm_head_gpu {
                        GpuLinearWeight::Bf16(mat) => mat.buf.ptr as *const c_void,
                        GpuLinearWeight::Q4(_) => d_w_guard.as_ref().unwrap().ptr as *const c_void,
                    }
                };
                let out_ptr = unsafe { pool.d_norm_h.ptr.cast::<f32>().add(offset * d) as *mut c_void };
                check_rocblas(
                    unsafe {
                        rocblas_gemm_ex(
                            gpu.handle,
                            ROCBLAS_OPERATION_NONE,
                            ROCBLAS_OPERATION_NONE,
                            d as c_int,
                            chunk as c_int,
                            vocab as c_int,
                            (&alpha as *const f32).cast::<c_void>(),
                            d_w_ptr,
                            ROCBLAS_DATATYPE_BF16_R,
                            d as c_int,
                            d_grad_bf16.ptr as *const c_void,
                            ROCBLAS_DATATYPE_BF16_R,
                            vocab as c_int,
                            (&beta as *const f32).cast::<c_void>(),
                            out_ptr as *const c_void,
                            ROCBLAS_DATATYPE_F32_R,
                            d as c_int,
                            out_ptr,
                            ROCBLAS_DATATYPE_F32_R,
                            d as c_int,
                            ROCBLAS_DATATYPE_F32_R,
                            ROCBLAS_GEMM_ALGO_STANDARD,
                            0,
                            0,
                        )
                    },
                    "rocblas_gemm_ex(packed_ce_lm_head_bwd)",
                )?;
            }
            offset += chunk;
        }
        if need_nll {
            let mut host_nll = vec![0.0f32; sel_rows];
            d_nll.copy_to_f32_slice(&mut host_nll)?;
            Ok(host_nll)
        } else {
            Ok(Vec::new())
        }
    }

    /// 100% GPU-resident top-K backward pass accumulating exact analytical `(mlp_experts, o_experts)`
    /// `(dA, dB)` gradients directly into `accum` in VRAM (zero activation D2H/H2D, zero CPU loops!).
    #[allow(clippy::too_many_arguments)]
    pub fn backprop_top_k_pooled_gpu(
        &self,
        gpu: &RocmBackend,
        start_layer: usize,
        pool: &GpuTopKSeqPool,
        cached_layers: &[GpuTopKLayerCache],
        token_scale: f32,
        accum: &mut GpuTopKGradAccum,
    ) -> Result<(), String> {
        if token_scale == 0.0 || !token_scale.is_finite() || pool.sel_rows == 0 {
            return Ok(());
        }
        self.backprop_top_k_pooled_rows_gpu(
            gpu,
            start_layer,
            pool,
            cached_layers,
            None,
            token_scale,
            accum,
        )
    }

    /// Packed multi-sequence GPU top-K backward pass supporting per-row scales (exact SFT + CPO-SimPO).
    #[allow(clippy::too_many_arguments)]
    pub fn backprop_top_k_pooled_rows_gpu(
        &self,
        gpu: &RocmBackend,
        start_layer: usize,
        pool: &GpuTopKSeqPool,
        cached_layers: &[GpuTopKLayerCache],
        row_scales: Option<&[f32]>,
        uniform_scale: f32,
        accum: &mut GpuTopKGradAccum,
    ) -> Result<(), String> {
        if pool.sel_rows == 0 {
            return Ok(());
        }
        if let Some(rs) = row_scales {
            if rs.len() != pool.sel_rows {
                return Err(format!(
                    "backprop_top_k_pooled_rows_gpu row_scales len={} != sel_rows={}.",
                    rs.len(),
                    pool.sel_rows
                ));
            }
        } else if uniform_scale == 0.0 || !uniform_scale.is_finite() {
            return Ok(());
        }
        let s = pool.sel_rows;
        let d = self.config.hidden_size;
        let q_dim = self.config.num_attention_heads * self.config.head_dim;
        let inter = self.config.intermediate_size;
        let num_layers = self.blocks.len().saturating_sub(start_layer);
        let rank = accum.rank;
        let o_rank = accum.o_rank;
        let stream: HipStream = ptr::null_mut();

        // 1. Scale `d_norm_h` by per-row or uniform scale and backprop through `final_norm` -> `accum.d_grad_cur`.
        let sd = s * d;
        if let Some(rs) = row_scales {
            accum.d_row_scales.upload_f32_slice(rs)?;
            check_hip(
                unsafe {
                    tc_scale_rows_f32(
                        pool.d_norm_h.ptr.cast::<f32>(),
                        accum.d_row_scales.ptr.cast::<f32>(),
                        accum.d_grad_tmp.ptr.cast::<f32>(),
                        s as c_int,
                        d as c_int,
                        stream,
                    )
                },
                "tc_scale_rows_f32(d_norm_h)",
            )?;
        } else {
            check_hip(
                unsafe {
                    tc_scale_f32(
                        pool.d_norm_h.ptr.cast::<f32>(),
                        accum.d_grad_tmp.ptr.cast::<f32>(),
                        uniform_scale,
                        sd as c_int,
                        stream,
                    )
                },
                "tc_scale_f32(d_norm_h)",
            )?;
        }
        check_hip(
            unsafe {
                tc_rms_norm_backward_f32(
                    accum.d_grad_tmp.ptr.cast::<f32>(),
                    pool.d_x_out.ptr.cast::<f32>(),
                    self.final_norm_gpu.ptr.cast::<f32>(),
                    accum.d_grad_cur.ptr.cast::<f32>(),
                    s as c_int,
                    d as c_int,
                    self.config.rms_norm_eps,
                    0,
                    stream,
                )
            },
            "tc_rms_norm_backward_f32(final_norm)",
        )?;

        let alpha_one: f32 = 1.0;
        let beta_zero: f32 = 0.0;
        let beta_one: f32 = 1.0;

        let d_y_bytes = sd
            .checked_mul(std::mem::size_of::<u16>())
            .ok_or_else(|| "backprop_top_k_pooled_gpu d_y bytes overflow.".to_string())?;
        let d_act_bytes = s
            .checked_mul(inter.max(d))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "backprop_top_k_pooled_gpu d_act bytes overflow.".to_string())?;
        let d_gu_bf16_bytes = s
            .checked_mul(2 * inter)
            .and_then(|n| n.checked_mul(std::mem::size_of::<u16>()))
            .ok_or_else(|| "backprop_top_k_pooled_gpu d_gu_bf16 bytes overflow.".to_string())?;
        RocmBackend::ensure_scratch(&gpu.scratch_in, d_y_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_out, d_act_bytes)?;
        RocmBackend::ensure_scratch(&gpu.scratch_ce_grad_bf16, d_gu_bf16_bytes)?;
        let in_guard = gpu.scratch_in.borrow();
        let d_act_guard = gpu.scratch_out.borrow();
        let d_gu_guard = gpu.scratch_ce_grad_bf16.borrow();
        let d_y_bf16 = in_guard.as_ref().unwrap();
        let d_act_buf = d_act_guard.as_ref().unwrap();
        let d_gu_bf16_buf = d_gu_guard.as_ref().unwrap();

        let run_t_gemm = |w: &GpuLinearWeight,
                          cached_bf16: Option<&DeviceBuf>,
                          in_ptr: *const c_void,
                          out_ptr: *mut c_void,
                          out_f: usize,
                          in_f: usize|
         -> Result<(), String> {
            let launch = |d_w_bf16: *const c_void| -> Result<(), String> {
                check_rocblas(
                    unsafe {
                        rocblas_gemm_ex(
                            gpu.handle,
                            ROCBLAS_OPERATION_NONE,
                            ROCBLAS_OPERATION_NONE,
                            in_f as c_int,
                            s as c_int,
                            out_f as c_int,
                            (&alpha_one as *const f32).cast::<c_void>(),
                            d_w_bf16,
                            ROCBLAS_DATATYPE_BF16_R,
                            in_f as c_int,
                            in_ptr,
                            ROCBLAS_DATATYPE_BF16_R,
                            out_f as c_int,
                            (&beta_zero as *const f32).cast::<c_void>(),
                            out_ptr as *const c_void,
                            ROCBLAS_DATATYPE_F32_R,
                            in_f as c_int,
                            out_ptr,
                            ROCBLAS_DATATYPE_F32_R,
                            in_f as c_int,
                            ROCBLAS_DATATYPE_F32_R,
                            ROCBLAS_GEMM_ALGO_STANDARD,
                            0,
                            0,
                        )
                    },
                    "rocblas_gemm_ex(pooled_mlp_bwd)",
                )
            };
            if let Some(buf) = cached_bf16 {
                return launch(buf.ptr as *const c_void);
            }
            match w {
                GpuLinearWeight::Bf16(mat) => launch(mat.buf.ptr as *const c_void),
                GpuLinearWeight::Q4(mat) => {
                    let w_bytes = out_f
                        .checked_mul(in_f)
                        .and_then(|n| n.checked_mul(2))
                        .ok_or_else(|| "pooled mlp dequant overflow.".to_string())?;
                    RocmBackend::ensure_scratch(&gpu.scratch_dequant_bf16, w_bytes)?;
                    let w_guard = gpu.scratch_dequant_bf16.borrow();
                    let d_w = w_guard.as_ref().unwrap();
                    check_hip(
                        unsafe {
                            tc_dequant_q4_to_bf16(
                                mat.qdata_buf.ptr.cast::<u8>(),
                                mat.scales_buf.ptr.cast::<u16>(),
                                d_w.ptr.cast::<u16>(),
                                out_f as c_int,
                                in_f as c_int,
                                stream,
                            )
                        },
                        "tc_dequant_q4_to_bf16(pooled_mlp_bwd)",
                    )?;
                    launch(d_w.ptr as *const c_void)
                }
            }
        };

        // Helper: GPU LoRA `(dA, dB)` accumulation (and optional `d_h_out += d_hidden @ A^T`).
        let accum_lora_gpu = |d_h_in: *const f32,
                              d_out: *const f32,
                              d_a: *const f32,
                              d_b: *const f32,
                              d_grad_a: *mut f32,
                              d_grad_b: *mut f32,
                              d_h_add_back: Option<*mut f32>,
                              in_dim: usize,
                              out_dim: usize,
                              r: usize|
         -> Result<(), String> {
            if r == 0 {
                return Ok(());
            }
            let d_hid = accum.d_lora_hid.ptr.cast::<f32>();
            let d_dhid = accum.d_lora_dhid.ptr.cast::<f32>();
            // 1. hid[S, R] = h_in[S, I] @ A[I, R]
            check_rocblas(
                unsafe {
                    rocblas_sgemm(
                        gpu.handle,
                        ROCBLAS_OPERATION_NONE,
                        ROCBLAS_OPERATION_NONE,
                        r as c_int,
                        s as c_int,
                        in_dim as c_int,
                        &alpha_one,
                        d_a,
                        r as c_int,
                        d_h_in,
                        in_dim as c_int,
                        &beta_zero,
                        d_hid,
                        r as c_int,
                    )
                },
                "rocblas_sgemm(lora_hid)",
            )?;
            // 2. grad_B[R, O] += hid^T[R, S] @ d_out[S, O]
            check_rocblas(
                unsafe {
                    rocblas_sgemm(
                        gpu.handle,
                        ROCBLAS_OPERATION_NONE,
                        ROCBLAS_OPERATION_TRANSPOSE,
                        out_dim as c_int,
                        r as c_int,
                        s as c_int,
                        &alpha_one,
                        d_out,
                        out_dim as c_int,
                        d_hid,
                        r as c_int,
                        &beta_one,
                        d_grad_b,
                        out_dim as c_int,
                    )
                },
                "rocblas_sgemm(lora_grad_b)",
            )?;
            // 3. d_hid[S, R] = d_out[S, O] @ B^T[O, R]
            check_rocblas(
                unsafe {
                    rocblas_sgemm(
                        gpu.handle,
                        ROCBLAS_OPERATION_TRANSPOSE,
                        ROCBLAS_OPERATION_NONE,
                        r as c_int,
                        s as c_int,
                        out_dim as c_int,
                        &alpha_one,
                        d_b,
                        out_dim as c_int,
                        d_out,
                        out_dim as c_int,
                        &beta_zero,
                        d_dhid,
                        r as c_int,
                    )
                },
                "rocblas_sgemm(lora_dhid)",
            )?;
            // 4. grad_A[I, R] += h_in^T[I, S] @ d_hid[S, R]
            check_rocblas(
                unsafe {
                    rocblas_sgemm(
                        gpu.handle,
                        ROCBLAS_OPERATION_NONE,
                        ROCBLAS_OPERATION_TRANSPOSE,
                        r as c_int,
                        in_dim as c_int,
                        s as c_int,
                        &alpha_one,
                        d_dhid,
                        r as c_int,
                        d_h_in,
                        in_dim as c_int,
                        &beta_one,
                        d_grad_a,
                        r as c_int,
                    )
                },
                "rocblas_sgemm(lora_grad_a)",
            )?;
            // 5. Optional: d_h_mlp[S, I] += d_hid[S, R] @ A^T[R, I]
            if let Some(d_back) = d_h_add_back {
                check_rocblas(
                    unsafe {
                        rocblas_sgemm(
                            gpu.handle,
                            ROCBLAS_OPERATION_TRANSPOSE,
                            ROCBLAS_OPERATION_NONE,
                            in_dim as c_int,
                            s as c_int,
                            r as c_int,
                            &alpha_one,
                            d_a,
                            r as c_int,
                            d_dhid,
                            r as c_int,
                            &beta_one,
                            d_back,
                            in_dim as c_int,
                        )
                    },
                    "rocblas_sgemm(lora_dx_in)",
                )?;
            }
            Ok(())
        };

        for li in (0..num_layers).rev() {
            let block = &self.blocks[start_layer + li];
            // A. MLP backward chain on GPU: d_y_bf16 -> d_act -> SwiGLU_bwd -> d_h_mlp (in d_act_buf)
            check_hip(
                unsafe {
                    tc_f32_to_bf16(
                        accum.d_grad_cur.ptr.cast::<f32>(),
                        d_y_bf16.ptr.cast::<u16>(),
                        sd as c_int,
                        stream,
                    )
                },
                "tc_f32_to_bf16(d_grad_cur)",
            )?;
            let (cw_down, cw_gu) = cached_layers
                .get(li)
                .map_or((None, None), |c| (c.w_down.as_ref(), c.w_gate_up.as_ref()));
            run_t_gemm(
                &block.w_down,
                cw_down,
                d_y_bf16.ptr as *const c_void,
                d_act_buf.ptr,
                d,
                inter,
            )?;
            check_hip(
                unsafe {
                    tc_swiglu_backward_f32_to_bf16(
                        d_act_buf.ptr.cast::<f32>(),
                        pool.d_gate_up[li].ptr.cast::<f32>(),
                        d_gu_bf16_buf.ptr.cast::<u16>(),
                        s as c_int,
                        inter as c_int,
                        stream,
                    )
                },
                "tc_swiglu_backward_f32_to_bf16(pooled)",
            )?;
            run_t_gemm(
                &block.w_gate_up,
                cw_gu,
                d_gu_bf16_buf.ptr as *const c_void,
                d_act_buf.ptr,
                2 * inter,
                d,
            )?;
            // B. Accumulate mlp_experts (dA, dB) AND add (d_x @ B^T) @ A^T into d_h_mlp (d_act_buf)!
            accum_lora_gpu(
                pool.d_h_mlp[li].ptr.cast::<f32>(),
                accum.d_grad_cur.ptr.cast::<f32>(),
                accum.d_a_mlp[li].ptr.cast::<f32>(),
                accum.d_b_mlp[li].ptr.cast::<f32>(),
                accum.d_grad_a_mlp[li].ptr.cast::<f32>(),
                accum.d_grad_b_mlp[li].ptr.cast::<f32>(),
                Some(d_act_buf.ptr.cast::<f32>()),
                d,
                d,
                rank,
            )?;
            // C. Residual + Norm2 backward in-place: d_grad_cur = d_x_out + rms_norm_bwd(d_h_mlp, x_mid, norm2_w)
            check_hip(
                unsafe {
                    tc_rms_norm_backward_f32(
                        d_act_buf.ptr.cast::<f32>(),
                        pool.d_x_mid[li].ptr.cast::<f32>(),
                        block.norm2_gpu.ptr.cast::<f32>(),
                        accum.d_grad_cur.ptr.cast::<f32>(),
                        s as c_int,
                        d as c_int,
                        block.rms_norm_eps,
                        1,
                        stream,
                    )
                },
                "tc_rms_norm_backward_f32(norm2)",
            )?;
            // D. Accumulate o_experts (dA_o, dB_o) from d_h_o[li] and d_x_mid (accum.d_grad_cur)!
            accum_lora_gpu(
                pool.d_h_o[li].ptr.cast::<f32>(),
                accum.d_grad_cur.ptr.cast::<f32>(),
                accum.d_a_o[li].ptr.cast::<f32>(),
                accum.d_b_o[li].ptr.cast::<f32>(),
                accum.d_grad_a_o[li].ptr.cast::<f32>(),
                accum.d_grad_b_o[li].ptr.cast::<f32>(),
                None,
                q_dim,
                d,
                o_rank,
            )?;
        }
        Ok(())
    }
}

/// Pre-dequantized BF16 weight cache for one trainable transformer layer (`w_qkv`, `w_o`, `w_down`, `w_gate_up`).
pub struct GpuTopKLayerCache {
    pub w_qkv: Option<DeviceBuf>,
    pub w_o: Option<DeviceBuf>,
    pub w_down: Option<DeviceBuf>,
    pub w_gate_up: Option<DeviceBuf>,
}

/// Reusable VRAM activation pool for one sequence in GPU-resident top-K LoRA training
/// (allocated once per training call: zero per-sequence `hipMalloc`/`hipFree`!).
pub struct GpuTopKSeqPool {
    pub num_layers: usize,
    pub max_sel_rows: usize,
    pub sel_rows: usize,
    pub d_h_mlp: Vec<DeviceBuf>,
    pub d_h_o: Vec<DeviceBuf>,
    pub d_x_mid: Vec<DeviceBuf>,
    pub d_gate_up: Vec<DeviceBuf>,
    pub d_x_out: DeviceBuf,
    pub d_norm_h: DeviceBuf,
    pub d_logits_chunk: DeviceBuf,
}

impl GpuTopKSeqPool {
    pub fn allocate(cfg: &ModelConfig, num_layers: usize, max_sel_rows: usize) -> Result<Self, String> {
        let rows = max_sel_rows.max(1);
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let f32_sz = std::mem::size_of::<f32>();
        let d_bytes = rows
            .checked_mul(d)
            .and_then(|n| n.checked_mul(f32_sz))
            .ok_or_else(|| "GpuTopKSeqPool d_bytes overflow.".to_string())?;
        let q_bytes = rows
            .checked_mul(q_dim)
            .and_then(|n| n.checked_mul(f32_sz))
            .ok_or_else(|| "GpuTopKSeqPool q_bytes overflow.".to_string())?;
        let gu_bytes = rows
            .checked_mul(2)
            .and_then(|n| n.checked_mul(inter))
            .and_then(|n| n.checked_mul(f32_sz))
            .ok_or_else(|| "GpuTopKSeqPool gu_bytes overflow.".to_string())?;
        let logits_bytes = LM_HEAD_TRAIN_CHUNK
            .checked_mul(cfg.vocab_size)
            .and_then(|n| n.checked_mul(f32_sz))
            .ok_or_else(|| "GpuTopKSeqPool logits_bytes overflow.".to_string())?;
        let mut d_h_mlp = Vec::with_capacity(num_layers);
        let mut d_h_o = Vec::with_capacity(num_layers);
        let mut d_x_mid = Vec::with_capacity(num_layers);
        let mut d_gate_up = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            d_h_mlp.push(DeviceBuf::alloc_bytes(d_bytes)?);
            d_h_o.push(DeviceBuf::alloc_bytes(q_bytes)?);
            d_x_mid.push(DeviceBuf::alloc_bytes(d_bytes)?);
            d_gate_up.push(DeviceBuf::alloc_bytes(gu_bytes)?);
        }
        Ok(Self {
            num_layers,
            max_sel_rows: rows,
            sel_rows: 0,
            d_h_mlp,
            d_h_o,
            d_x_mid,
            d_gate_up,
            d_x_out: DeviceBuf::alloc_bytes(d_bytes)?,
            d_norm_h: DeviceBuf::alloc_bytes(d_bytes)?,
            d_logits_chunk: DeviceBuf::alloc_bytes(logits_bytes)?,
        })
    }
}

/// Persistent GPU-resident LoRA weight & gradient accumulator across a full training step.
pub struct GpuTopKGradAccum {
    pub rank: usize,
    pub o_rank: usize,
    pub d_a_mlp: Vec<DeviceBuf>,
    pub d_b_mlp: Vec<DeviceBuf>,
    pub d_grad_a_mlp: Vec<DeviceBuf>,
    pub d_grad_b_mlp: Vec<DeviceBuf>,
    pub d_a_o: Vec<DeviceBuf>,
    pub d_b_o: Vec<DeviceBuf>,
    pub d_grad_a_o: Vec<DeviceBuf>,
    pub d_grad_b_o: Vec<DeviceBuf>,
    pub d_grad_cur: DeviceBuf,
    pub d_grad_tmp: DeviceBuf,
    pub d_lora_hid: DeviceBuf,
    pub d_lora_dhid: DeviceBuf,
    pub d_row_scales: DeviceBuf,
}

impl GpuTopKGradAccum {
    pub fn allocate(
        cfg: &ModelConfig,
        num_layers: usize,
        max_sel_rows: usize,
        rank: usize,
        o_rank: usize,
    ) -> Result<Self, String> {
        let rows = max_sel_rows.max(1);
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let f32_sz = std::mem::size_of::<f32>();
        let d_rows_bytes = rows * d * f32_sz;
        let max_r = rank.max(o_rank).max(1);
        let lora_tmp_bytes = rows * max_r * f32_sz;
        let mlp_a_bytes = (d * rank).max(1) * f32_sz;
        let mlp_b_bytes = (rank * d).max(1) * f32_sz;
        let o_a_bytes = (q_dim * o_rank).max(1) * f32_sz;
        let o_b_bytes = (o_rank * d).max(1) * f32_sz;

        let mut d_a_mlp = Vec::with_capacity(num_layers);
        let mut d_b_mlp = Vec::with_capacity(num_layers);
        let mut d_grad_a_mlp = Vec::with_capacity(num_layers);
        let mut d_grad_b_mlp = Vec::with_capacity(num_layers);
        let mut d_a_o = Vec::with_capacity(num_layers);
        let mut d_b_o = Vec::with_capacity(num_layers);
        let mut d_grad_a_o = Vec::with_capacity(num_layers);
        let mut d_grad_b_o = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            d_a_mlp.push(DeviceBuf::alloc_bytes(mlp_a_bytes)?);
            d_b_mlp.push(DeviceBuf::alloc_bytes(mlp_b_bytes)?);
            d_grad_a_mlp.push(DeviceBuf::alloc_bytes(mlp_a_bytes)?);
            d_grad_b_mlp.push(DeviceBuf::alloc_bytes(mlp_b_bytes)?);
            d_a_o.push(DeviceBuf::alloc_bytes(o_a_bytes)?);
            d_b_o.push(DeviceBuf::alloc_bytes(o_b_bytes)?);
            d_grad_a_o.push(DeviceBuf::alloc_bytes(o_a_bytes)?);
            d_grad_b_o.push(DeviceBuf::alloc_bytes(o_b_bytes)?);
        }
        Ok(Self {
            rank,
            o_rank,
            d_a_mlp,
            d_b_mlp,
            d_grad_a_mlp,
            d_grad_b_mlp,
            d_a_o,
            d_b_o,
            d_grad_a_o,
            d_grad_b_o,
            d_grad_cur: DeviceBuf::alloc_bytes(d_rows_bytes)?,
            d_grad_tmp: DeviceBuf::alloc_bytes(d_rows_bytes)?,
            d_lora_hid: DeviceBuf::alloc_bytes(lora_tmp_bytes)?,
            d_lora_dhid: DeviceBuf::alloc_bytes(lora_tmp_bytes)?,
            d_row_scales: DeviceBuf::alloc_bytes(rows * f32_sz)?,
        })
    }

    /// Uploads current step's `(mlp, o)` LoRA weights and zeros all GPU gradient accumulators.
    pub fn begin_step(
        &self,
        ab_mlp: &[(Vec<f32>, Vec<f32>)],
        ab_o: &[(Vec<f32>, Vec<f32>)],
    ) -> Result<(), String> {
        if ab_mlp.len() != self.d_a_mlp.len() || ab_o.len() != self.d_a_o.len() {
            return Err("GpuTopKGradAccum::begin_step LoRA snapshot count mismatch.".to_string());
        }
        for (li, ((am, bm), (ao, bo))) in ab_mlp.iter().zip(ab_o.iter()).enumerate() {
            if !am.is_empty() {
                self.d_a_mlp[li].upload_f32_slice(am)?;
                self.d_b_mlp[li].upload_f32_slice(bm)?;
            }
            if !ao.is_empty() {
                self.d_a_o[li].upload_f32_slice(ao)?;
                self.d_b_o[li].upload_f32_slice(bo)?;
            }
            for buf in [
                &self.d_grad_a_mlp[li],
                &self.d_grad_b_mlp[li],
                &self.d_grad_a_o[li],
                &self.d_grad_b_o[li],
            ] {
                check_hip(
                    unsafe { hipMemsetAsync(buf.ptr, 0, buf.bytes, ptr::null_mut()) },
                    "hipMemsetAsync(grad_zero)",
                )?;
            }
        }
        Ok(())
    }

    /// Downloads accumulated step gradients once per step (64 KB/layer) into host slices.
    pub fn download_grads(
        &self,
        grad_a_mlp: &mut [Vec<f32>],
        grad_b_mlp: &mut [Vec<f32>],
        grad_a_o: &mut [Vec<f32>],
        grad_b_o: &mut [Vec<f32>],
    ) -> Result<(), String> {
        for li in 0..self.d_grad_a_mlp.len() {
            self.d_grad_a_mlp[li].copy_to_f32_slice(&mut grad_a_mlp[li])?;
            self.d_grad_b_mlp[li].copy_to_f32_slice(&mut grad_b_mlp[li])?;
            self.d_grad_a_o[li].copy_to_f32_slice(&mut grad_a_o[li])?;
            self.d_grad_b_o[li].copy_to_f32_slice(&mut grad_b_o[li])?;
        }
        Ok(())
    }
}

/// Captured final-layer activations and logits over answer-token rows for analytical LoRA backprop.
#[derive(Debug, Clone)]
pub struct FinalLayerActivations {
    pub rows: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub h_mlp: Vec<f32>,
    pub x_out: Vec<f32>,
    pub final_norm_w: Vec<f32>,
    pub logits: Vec<f32>,
}

/// Batched GPU-resident per-layer KV cache (`[batch_size, max_seq, kv_dim]` f32 for K and V).
/// Enables `B <= 8` independent prompts to share ONE Q4 weight pass per decode step (~5x faster eval).
pub struct GpuBatchedLayerKvCache {
    k_buf: DeviceBuf,
    v_buf: DeviceBuf,
    pub batch_size: usize,
    pub max_seq: usize,
    pub kv_dim: usize,
}

impl GpuBatchedLayerKvCache {
    pub fn allocate(batch_size: usize, max_seq: usize, kv_dim: usize) -> Result<Self, String> {
        let bytes = batch_size
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(kv_dim))
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "GpuBatchedLayerKvCache size overflow.".to_string())?;
        Ok(Self {
            k_buf: DeviceBuf::alloc_bytes(bytes)?,
            v_buf: DeviceBuf::alloc_bytes(bytes)?,
            batch_size,
            max_seq,
            kv_dim,
        })
    }

    /// Copies a prefilled single-sequence KV cache `[0..seq_len]` into batch slot `slot` via D2D copy.
    pub fn copy_slot_from(
        &self,
        slot: usize,
        src: &GpuLayerKvCache,
        seq_len: usize,
    ) -> Result<(), String> {
        if slot >= self.batch_size
            || seq_len > self.max_seq
            || seq_len > src.max_seq
            || self.kv_dim != src.kv_dim
        {
            return Err(format!(
                "Batched KV slot copy out of bounds: slot={slot}/{}, seq={seq_len}/(dst={}, src={}), kv_dim={}/{}",
                self.batch_size, self.max_seq, src.max_seq, self.kv_dim, src.kv_dim
            ));
        }
        let bytes = seq_len
            .checked_mul(self.kv_dim)
            .and_then(|n| n.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| "Batched KV slot copy byte size overflow.".to_string())?;
        if bytes == 0 {
            return Ok(());
        }
        let dst_offset_elems = slot
            .checked_mul(self.max_seq)
            .and_then(|n| n.checked_mul(self.kv_dim))
            .ok_or_else(|| "Batched KV slot offset overflow.".to_string())?;
        unsafe {
            let k_dst = self.k_buf.ptr.cast::<f32>().add(dst_offset_elems).cast::<c_void>();
            let v_dst = self.v_buf.ptr.cast::<f32>().add(dst_offset_elems).cast::<c_void>();
            check_hip(
                hipMemcpyAsync(
                    k_dst,
                    src.k_buf.ptr as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    ptr::null_mut(),
                ),
                "hipMemcpyAsync(D2D batched K)",
            )?;
            check_hip(
                hipMemcpyAsync(
                    v_dst,
                    src.v_buf.ptr as *const c_void,
                    bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                    ptr::null_mut(),
                ),
                "hipMemcpyAsync(D2D batched V)",
            )?;
        }
        Ok(())
    }
}

/// Captured top-K layer `h_mlp` activations, final `x_out`, and LM-head logits for multi-layer LoRA.
#[derive(Debug, Clone)]
pub struct TopKLayerActivations {
    pub layer_indices: Vec<usize>,
    pub h_mlp_per_layer: Vec<Vec<f32>>,
    pub rows: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub x_out: Vec<f32>,
    pub final_norm_w: Vec<f32>,
    pub logits: Vec<f32>,
}

/// Fused GPU top-K forward + cross-entropy NLL + LM-head backward output (zero D2H logit/gate_up copies!).
pub struct TopKBackwardActivations {
    pub layer_indices: Vec<usize>,
    pub h_mlp_per_layer: Vec<Vec<f32>>,
    pub h_o_per_layer: Vec<Vec<f32>>,
    pub x_mid_per_layer: Vec<Vec<f32>>,
    pub d_gate_up_per_layer: Vec<Option<DeviceBuf>>,
    pub norm2_w_per_layer: Vec<Vec<f32>>,
    pub rows: usize,
    pub hidden_size: usize,
    pub q_dim: usize,
    pub x_out: Vec<f32>,
    pub final_norm_w: Vec<f32>,
    pub nll_sum: f64,
    pub d_norm_h: Vec<f32>,
}

/// `SpecDecodeBackend` adapter over one hot-resident GPU model and KV cache set.
///
/// A single-token batch reuses the captured static HIP Graph when no expert
/// deltas are active; multi-token verification always uses the eager batched path.
pub struct GpuGreedySpecBackend<'a> {
    pub model: &'a mut GpuResidentModel,
    pub gpu: &'a RocmBackend,
    pub caches: &'a mut [GpuLayerKvCache],
    pub ws: &'a mut GpuWorkspace,
    pub decode_graph: Option<&'a GpuDecodeGraph>,
}

impl crate::engine::spec_decode::SpecDecodeBackend for GpuGreedySpecBackend<'_> {
    fn greedy_argmaxes(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>, String> {
        if tokens.len() == 1 && self.model.can_graph_decode() {
            if let Some(graph) = self.decode_graph {
                if graph.matches_model(self.ws, self.caches, self.model) {
                    let id = self.model.forward_decode_graphed(
                        tokens[0],
                        start_pos,
                        self.caches,
                        self.ws,
                        graph,
                    )?;
                    return Ok(vec![id]);
                }
            }
        }
        self.model
            .forward_multi_argmax_gpu(self.gpu, tokens, start_pos, self.caches, self.ws)
    }

    fn truncate_kv(&mut self, len: usize) {
        for cache in self.caches.iter_mut() {
            cache.truncate(len);
        }
    }

    fn max_kv_rows(&self) -> Option<usize> {
        self.caches.first().map(|c| c.max_seq)
    }
}

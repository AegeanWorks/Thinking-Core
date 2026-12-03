//! Direct Rust FFI GPU backend for AMD ROCm 7.2+ (`libamdhip64` + `librocblas`).
//!
//! Enabled strictly via `--features rocm` (WSL2 Ubuntu 24.04 + `librocdxg` or
//! native Linux ROCm). Zero Python, zero extra crate dependencies, RAII VRAM
//! management, and exact row-major `rocblas_sgemm` execution on RX 9060 XT (`gfx1200`).

use crate::backend::{CpuBackend, Tensor2D, TensorBackend};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;

type HipError = c_int;
type RocblasStatus = c_int;
type RocblasHandle = *mut c_void;

const HIP_SUCCESS: HipError = 0;
const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

const ROCBLAS_STATUS_SUCCESS: RocblasStatus = 0;
const ROCBLAS_OPERATION_NONE: c_int = 111;

extern "C" {
    fn hipGetDeviceCount(count: *mut c_int) -> HipError;
    fn hipDeviceGetName(name: *mut c_char, len: c_int, device: c_int) -> HipError;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipError;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> HipError;
    fn hipFree(ptr: *mut c_void) -> HipError;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, size_bytes: usize, kind: c_int) -> HipError;
    fn hipDeviceSynchronize() -> HipError;
    fn hipGetErrorString(error: HipError) -> *const c_char;

    fn rocblas_create_handle(handle: *mut RocblasHandle) -> RocblasStatus;
    fn rocblas_destroy_handle(handle: RocblasHandle) -> RocblasStatus;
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
struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
}

impl DeviceBuf {
    fn alloc_bytes(bytes: usize) -> Result<Self, String> {
        let alloc_size = bytes.max(4);
        let mut ptr: *mut c_void = ptr::null_mut();
        check_hip(unsafe { hipMalloc(&mut ptr, alloc_size) }, "hipMalloc")?;
        Ok(Self { ptr, bytes })
    }

    fn from_f32_slice(data: &[f32]) -> Result<Self, String> {
        let bytes = std::mem::size_of_val(data);
        let buf = Self::alloc_bytes(bytes)?;
        if bytes > 0 {
            check_hip(
                unsafe {
                    hipMemcpy(
                        buf.ptr,
                        data.as_ptr().cast::<c_void>(),
                        bytes,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    )
                },
                "hipMemcpy(H2D)",
            )?;
        }
        Ok(buf)
    }

    fn copy_to_f32_slice(&self, out: &mut [f32]) -> Result<(), String> {
        let bytes = std::mem::size_of_val(out);
        if bytes > self.bytes {
            return Err(format!(
                "DeviceBuf copy overflow: requested {bytes} bytes, allocated {}",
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
                "hipMemcpy(D2H)",
            )?;
        }
        Ok(())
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

/// Live AMD ROCm GPU backend executing `rocblas_sgemm` on RX 9060 XT (`gfx1200`).
pub struct RocmBackend {
    handle: RocblasHandle,
    device_info: RocmDeviceInfo,
}

impl RocmBackend {
    /// Initializes HIP device 0 and allocates a persistent `rocblas_handle`.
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
        })
    }

    /// Returns cached hardware info for the bound GPU.
    pub fn device_info(&self) -> &RocmDeviceInfo {
        &self.device_info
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

        // Row-major C[m,n] = A[m,k] * B[k,n] is equivalent to column-major C^T[n,m] = B^T[n,k] * A^T[k,m].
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

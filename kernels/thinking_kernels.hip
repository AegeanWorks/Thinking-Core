// Fused RDNA 4 (gfx1200) HIP kernels for zero-round-trip GPU-resident Thinking Core inference
// and static HIP Graph M=1 decode capture. Compiled strictly under `--features rocm`.

#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    uint32_t rounding_bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

// 1. Fused RMSNorm (f32 input + f32 weight) -> BF16 output directly in VRAM.
__global__ void k_rms_norm_f32_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    uint16_t* __restrict__ out_bf16,
    int d,
    float eps
) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* x_row = x + static_cast<size_t>(row) * d;
    uint16_t* o_row = out_bf16 + static_cast<size_t>(row) * d;

    float sum = 0.0f;
    for (int c = tid; c < d; c += blockDim.x) {
        float v = x_row[c];
        sum += v * v;
    }
    smem[tid] = sum;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float inv_rms = rsqrtf(smem[0] / static_cast<float>(d) + eps);

    for (int c = tid; c < d; c += blockDim.x) {
        float val = x_row[c] * inv_rms * w[c];
        o_row[c] = f32_to_bf16_rn(val);
    }
}

// 2. Fused Split-QKV + In-Place RoPE (Q & K) + Zero-Copy KV Cache Append!
// Replaces 4 separate launches with 1 single kernel.
// When `d_pos_len != nullptr`, reads `start_pos = d_pos_len[0]` from VRAM (for static HIP Graphs).
__global__ void k_split_qkv_rope_kv_append(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int rows,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int host_start_pos,
    const int32_t* __restrict__ d_pos_len,
    int use_rope,
    float theta
) {
    int start_pos = (d_pos_len != nullptr) ? d_pos_len[0] : host_start_pos;
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int total_qkv = q_dim + 2 * kv_dim;
    int half = head_dim / 2;

    // Work items:
    //   [0, rows * num_q_heads * half): Q pairs (split + optional RoPE)
    //   [q_work, q_work + rows * num_kv_heads * half): K pairs (split + optional RoPE -> k_cache)
    //   [q_work + k_work, q_work + 2*k_work): V pairs (split -> v_cache)
    int q_work = rows * num_q_heads * half;
    int k_work = rows * num_kv_heads * half;
    int total_work = q_work + 2 * k_work;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_work) return;

    if (idx < q_work) {
        int i = idx % half;
        int tmp = idx / half;
        int h = tmp % num_q_heads;
        int r = tmp / num_q_heads;

        size_t src_base = static_cast<size_t>(r) * total_qkv + static_cast<size_t>(h) * head_dim;
        size_t dst_base = static_cast<size_t>(r) * q_dim + static_cast<size_t>(h) * head_dim;
        float x0 = qkv[src_base + i];
        float x1 = qkv[src_base + i + half];
        if (use_rope) {
            float pos = static_cast<float>(start_pos + r);
            float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float s, c;
            __sincosf(pos * freq, &s, &c);
            q_out[dst_base + i] = x0 * c - x1 * s;
            q_out[dst_base + i + half] = x0 * s + x1 * c;
        } else {
            q_out[dst_base + i] = x0;
            q_out[dst_base + i + half] = x1;
        }
    } else if (idx < q_work + k_work) {
        int k_idx = idx - q_work;
        int i = k_idx % half;
        int tmp = k_idx / half;
        int h = tmp % num_kv_heads;
        int r = tmp / num_kv_heads;

        size_t src_base = static_cast<size_t>(r) * total_qkv + q_dim + static_cast<size_t>(h) * head_dim;
        size_t dst_base = static_cast<size_t>(start_pos + r) * kv_dim + static_cast<size_t>(h) * head_dim;
        float x0 = qkv[src_base + i];
        float x1 = qkv[src_base + i + half];
        if (use_rope) {
            float pos = static_cast<float>(start_pos + r);
            float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float s, c;
            __sincosf(pos * freq, &s, &c);
            k_cache[dst_base + i] = x0 * c - x1 * s;
            k_cache[dst_base + i + half] = x0 * s + x1 * c;
        } else {
            k_cache[dst_base + i] = x0;
            k_cache[dst_base + i + half] = x1;
        }
    } else {
        int v_idx = idx - q_work - k_work;
        int i = v_idx % half;
        int tmp = v_idx / half;
        int h = tmp % num_kv_heads;
        int r = tmp / num_kv_heads;

        size_t src_base = static_cast<size_t>(r) * total_qkv + q_dim + kv_dim + static_cast<size_t>(h) * head_dim;
        size_t dst_base = static_cast<size_t>(start_pos + r) * kv_dim + static_cast<size_t>(h) * head_dim;
        v_cache[dst_base + i] = qkv[src_base + i];
        v_cache[dst_base + i + half] = qkv[src_base + i + half];
    }
}

// 3. Fused Causal GQA Online-Softmax (FlashAttention-style) SDPA -> BF16 output in VRAM.
// When `d_pos_len != nullptr`, reads `start_pos = d_pos_len[0]`, `kv_len = d_pos_len[1]` from VRAM.
__global__ void k_gqa_sdpa_f32_to_bf16(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    uint16_t* __restrict__ out_bf16,
    int host_kv_len,
    int host_start_pos,
    const int32_t* __restrict__ d_pos_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    __shared__ float smem[256];
    int start_pos = (d_pos_len != nullptr) ? d_pos_len[0] : host_start_pos;
    int kv_len = (d_pos_len != nullptr) ? d_pos_len[1] : host_kv_len;

    int row = blockIdx.x;
    int qh = blockIdx.y;
    int tid = threadIdx.x;

    int group_size = num_q_heads / (num_kv_heads > 0 ? num_kv_heads : 1);
    if (group_size < 1) group_size = 1;
    int kvh = qh / group_size;

    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    float q_val = (tid < head_dim)
        ? q[static_cast<size_t>(row) * q_dim + static_cast<size_t>(qh) * head_dim + tid]
        : 0.0f;
    float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));

    int max_j = start_pos + row + 1;
    if (max_j > kv_len) max_j = kv_len;

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (int j = 0; j < max_j; ++j) {
        size_t kv_base = static_cast<size_t>(j) * kv_dim + static_cast<size_t>(kvh) * head_dim;
        float k_val = (tid < head_dim) ? k_cache[kv_base + tid] : 0.0f;
        smem[tid] = q_val * k_val;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid] += smem[tid + stride];
            }
            __syncthreads();
        }
        float score = smem[0] * inv_sqrt_d;
        // Barrier prevents faster wavefronts from overwriting smem[tid] in j+1 (WAR hazard).
        __syncthreads();
        float new_max = fmaxf(running_max, score);
        float alpha = (running_max == -INFINITY) ? 0.0f : expf(running_max - new_max);
        float p = expf(score - new_max);
        running_sum = running_sum * alpha + p;

        float v_val = (tid < head_dim) ? v_cache[kv_base + tid] : 0.0f;
        acc = acc * alpha + p * v_val;
        running_max = new_max;
    }

    if (tid < head_dim) {
        float out_val = (running_sum > 0.0f) ? (acc / running_sum) : 0.0f;
        out_bf16[static_cast<size_t>(row) * q_dim + static_cast<size_t>(qh) * head_dim + tid] =
            f32_to_bf16_rn(out_val);
    }
}

// 4. In-place residual add: x[i] += delta[i].
__global__ void k_add_residual_f32(float* __restrict__ x, const float* __restrict__ delta, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] += delta[idx];
    }
}

// 5. Fused SwiGLU from concatenated [gate | up] rows `[rows, 2 * inter]` -> `[rows, inter]` BF16.
__global__ void k_swiglu_fused_bf16(
    const float* __restrict__ gate_up,
    uint16_t* __restrict__ out_bf16,
    int rows,
    int inter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * inter;
    if (idx >= total) return;
    int r = idx / inter;
    int c = idx % inter;
    const float* row_ptr = gate_up + static_cast<size_t>(r) * (2 * inter);
    float g = row_ptr[c];
    float u = row_ptr[inter + c];
    float silu_g = g / (1.0f + expf(-g));
    out_bf16[idx] = f32_to_bf16_rn(silu_g * u);
}

// 5b. Separate gate/up SwiGLU (kept for standalone parity tests).
__global__ void k_swiglu_bf16(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    uint16_t* __restrict__ out_bf16,
    int n
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float g = gate[idx];
        float silu_g = g / (1.0f + expf(-g));
        out_bf16[idx] = f32_to_bf16_rn(silu_g * up[idx]);
    }
}

// 6. Single-block GPU argmax over [n] f32 logits -> 4-byte u32 token ID (or 0xFFFFFFFF on any NaN).
__global__ void k_argmax_f32(const float* __restrict__ logits, int n, uint32_t* __restrict__ out_idx) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ uint32_t s_nan[256];
    int tid = threadIdx.x;

    float best_v = -INFINITY;
    uint32_t best_i = 0;
    uint32_t local_nan = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = logits[i];
        if (isnan(v)) {
            local_nan = 1;
        } else if (v > best_v) {
            best_v = v;
            best_i = static_cast<uint32_t>(i);
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    s_nan[tid] = local_nan;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_nan[tid] |= s_nan[tid + stride];
            if (s_val[tid + stride] > s_val[tid] ||
                (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *out_idx = s_nan[0] ? 0xFFFFFFFFu : s_idx[0];
    }
}

static int next_pow2_clamped(int v) {
    int p = 32;
    while (p < v && p < 256) p <<= 1;
    return p;
}

extern "C" {

int tc_rms_norm_f32_to_bf16(
    const float* x,
    const float* w,
    uint16_t* out_bf16,
    int rows,
    int d,
    float eps,
    void* stream_ptr
) {
    if (rows <= 0 || d <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(k_rms_norm_f32_to_bf16, dim3(rows), dim3(256), 0, s, x, w, out_bf16, d, eps);
    return static_cast<int>(hipGetLastError());
}

int tc_split_qkv_rope_kv_append(
    const float* qkv,
    float* q_out,
    float* k_cache,
    float* v_cache,
    int rows,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int host_start_pos,
    const int32_t* d_pos_len,
    int use_rope,
    float theta,
    void* stream_ptr
) {
    int half = head_dim / 2;
    int total = rows * (num_q_heads + 2 * num_kv_heads) * half;
    if (total <= 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        k_split_qkv_rope_kv_append,
        dim3(blocks),
        dim3(threads),
        0,
        s,
        qkv,
        q_out,
        k_cache,
        v_cache,
        rows,
        num_q_heads,
        num_kv_heads,
        head_dim,
        host_start_pos,
        d_pos_len,
        use_rope,
        theta
    );
    return static_cast<int>(hipGetLastError());
}

int tc_gqa_sdpa_f32_to_bf16(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    uint16_t* out_bf16,
    int q_rows,
    int host_kv_len,
    int host_start_pos,
    const int32_t* d_pos_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    void* stream_ptr
) {
    if (q_rows <= 0 || num_q_heads <= 0 || head_dim <= 0) return 0;
    int threads = next_pow2_clamped(head_dim);
    dim3 grid(q_rows, num_q_heads);
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        k_gqa_sdpa_f32_to_bf16,
        grid,
        dim3(threads),
        0,
        s,
        q,
        k_cache,
        v_cache,
        out_bf16,
        host_kv_len,
        host_start_pos,
        d_pos_len,
        num_q_heads,
        num_kv_heads,
        head_dim
    );
    return static_cast<int>(hipGetLastError());
}

int tc_add_residual_f32(float* x, const float* delta, int n, void* stream_ptr) {
    if (n <= 0) return 0;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(k_add_residual_f32, dim3(blocks), dim3(threads), 0, s, x, delta, n);
    return static_cast<int>(hipGetLastError());
}

int tc_swiglu_fused_bf16(
    const float* gate_up,
    uint16_t* out_bf16,
    int rows,
    int inter,
    void* stream_ptr
) {
    int total = rows * inter;
    if (total <= 0) return 0;
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(k_swiglu_fused_bf16, dim3(blocks), dim3(threads), 0, s, gate_up, out_bf16, rows, inter);
    return static_cast<int>(hipGetLastError());
}

int tc_swiglu_bf16(const float* gate, const float* up, uint16_t* out_bf16, int n, void* stream_ptr) {
    if (n <= 0) return 0;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(k_swiglu_bf16, dim3(blocks), dim3(threads), 0, s, gate, up, out_bf16, n);
    return static_cast<int>(hipGetLastError());
}

int tc_argmax_f32(const float* logits, int n, uint32_t* out_idx, void* stream_ptr) {
    if (n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(k_argmax_f32, dim3(1), dim3(256), 0, s, logits, n, out_idx);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

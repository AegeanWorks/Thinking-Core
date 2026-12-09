// Fused RDNA 4 (gfx1200) HIP kernels for zero-round-trip GPU-resident Thinking Core inference
// and static HIP Graph M=1 decode capture. Compiled strictly under `--features rocm`.

#include <atomic>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t bits;
    memcpy(&bits, &v, sizeof(bits));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0x7fc0u; // preserve canonical quiet NaN instead of rounding to +-0/+Inf
    }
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

// 3b. Zero-barrier Wave32 float4 FlashAttention SDPA for head_dim == 128 (SmolLM3-3B / Llama / Qwen).
//     32 lanes x float4 = 128 dims in registers; 5-cycle __shfl_xor dot product; ZERO __syncthreads(), ZERO LDS!
static inline bool tc_is_wave32() {
    static std::atomic<int> cached[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        return false;
    }
    if (dev >= 0 && dev < 64) {
        int val = cached[dev].load(std::memory_order_relaxed);
        if (val != 0) {
            return val > 0;
        }
    }
    int ws = 64;
    if (hipDeviceGetAttribute(&ws, hipDeviceAttributeWarpSize, dev) != hipSuccess) {
        return false;
    }
    int res = (ws == 32) ? 1 : -1;
    if (dev >= 0 && dev < 64) {
        cached[dev].store(res, std::memory_order_relaxed);
    }
    return res > 0;
}

__global__ void k_gqa_sdpa_hd128_wave32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    uint16_t* __restrict__ out_bf16,
    int host_kv_len,
    int host_start_pos,
    const int32_t* __restrict__ d_pos_len,
    int num_q_heads,
    int num_kv_heads
) {
    int start_pos = (d_pos_len != nullptr) ? d_pos_len[0] : host_start_pos;
    int kv_len = (d_pos_len != nullptr) ? d_pos_len[1] : host_kv_len;

    int row = blockIdx.x;
    int qh = blockIdx.y;
    int lane = threadIdx.x; // 0..31

    int group_size = num_q_heads / (num_kv_heads > 0 ? num_kv_heads : 1);
    if (group_size < 1) group_size = 1;
    int kvh = qh / group_size;

    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;

    float4 qv = reinterpret_cast<const float4*>(
        q + static_cast<size_t>(row) * q_dim + static_cast<size_t>(qh) * 128
    )[lane];
    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    int max_j = start_pos + row + 1;
    if (max_j > kv_len) max_j = kv_len;

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j < max_j; ++j) {
        size_t kv_base = static_cast<size_t>(j) * kv_dim + static_cast<size_t>(kvh) * 128;
        float4 kv = reinterpret_cast<const float4*>(k_cache + kv_base)[lane];
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        dot += __shfl_xor(dot, 16, 32);
        dot += __shfl_xor(dot, 8, 32);
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);
        float score = dot * INV_SQRT_128;

        float new_max = fmaxf(running_max, score);
        float alpha = (running_max == -INFINITY) ? 0.0f : expf(running_max - new_max);
        float p = expf(score - new_max);
        running_sum = running_sum * alpha + p;

        float4 vv = reinterpret_cast<const float4*>(v_cache + kv_base)[lane];
        acc.x = acc.x * alpha + p * vv.x;
        acc.y = acc.y * alpha + p * vv.y;
        acc.z = acc.z * alpha + p * vv.z;
        acc.w = acc.w * alpha + p * vv.w;
        running_max = new_max;
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    size_t out_base = static_cast<size_t>(row) * q_dim + static_cast<size_t>(qh) * 128 + lane * 4;
    out_bf16[out_base + 0] = f32_to_bf16_rn(acc.x * inv_sum);
    out_bf16[out_base + 1] = f32_to_bf16_rn(acc.y * inv_sum);
    out_bf16[out_base + 2] = f32_to_bf16_rn(acc.z * inv_sum);
    out_bf16[out_base + 3] = f32_to_bf16_rn(acc.w * inv_sum);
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

// 6b. Multi-row GPU argmax: 1 block per row over [rows, n] f32 logits -> [rows] u32 IDs (0xFFFFFFFF on NaN).
__global__ void k_argmax_f32_rows(
    const float* __restrict__ logits,
    int n,
    uint32_t* __restrict__ out_idx
) {
    __shared__ float s_val[256];
    __shared__ uint32_t s_idx[256];
    __shared__ uint32_t s_nan[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(n);

    float best_v = -INFINITY;
    uint32_t best_i = 0;
    uint32_t local_nan = 0;
    for (int i = tid; i < n; i += blockDim.x) {
        float v = row_logits[i];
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
        out_idx[row] = s_nan[0] ? 0xFFFFFFFFu : s_idx[0];
    }
}

static __device__ __forceinline__ float bf16_to_f32_fast(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

// 7. Fused RDNA 4 (gfx1200) Group-32 Symmetric Q4_0 GEMV/GEMM (2-Row-Per-Warp ILP — RX 9060 XT optimum!):
//    a_bf16[rows, in_features] @ W_q4[out_features, in_features]^T -> c_f32[rows, out_features].
//    Each warp processes 2 output columns simultaneously, sharing the 128-bit `uint4` activation load
//    across both rows (2x less activation L1/L2 bandwidth + optimal RDNA 4 VGPR occupancy: 89.2 tok/s).
//    Lock-free Wave32 __shfl_down reduction on RDNA 3/4, portable smem fallback for Wave64.
__global__ void k_q4_gemm_bf16_in_f32_out(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qdata_u32,
    const uint16_t* __restrict__ scales_bf16,
    float* __restrict__ c_f32,
    int rows,
    int out_features,
    int in_features
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int out_col0 = (blockIdx.x * 4 + warp_id) * 2;
    int out_col1 = out_col0 + 1;
    int row = blockIdx.y;

    bool valid0 = (row < rows) && (out_col0 < out_features);
    bool valid1 = (row < rows) && (out_col1 < out_features);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (valid0) {
        int groups_per_row = in_features >> 5;
        int sub_group = lane >> 2;
        int word_in_group = lane & 3;
        size_t row_group_base0 = static_cast<size_t>(out_col0) * static_cast<size_t>(groups_per_row);
        size_t row_group_base1 = static_cast<size_t>(out_col1) * static_cast<size_t>(groups_per_row);
        const uint16_t* a_row = a_bf16 + static_cast<size_t>(row) * static_cast<size_t>(in_features);

        for (int g_base = 0; g_base < groups_per_row; g_base += 8) {
            int g = g_base + sub_group;
            if (g < groups_per_row) {
                uint4 av = *reinterpret_cast<const uint4*>(a_row + static_cast<size_t>(g) * 32 + word_in_group * 8);
                uint32_t a_pairs[4] = { av.x, av.y, av.z, av.w };

                size_t g_idx0 = row_group_base0 + static_cast<size_t>(g);
                uint32_t packed0 = qdata_u32[g_idx0 * 4 + word_in_group];
                float scale0 = bf16_to_f32_fast(scales_bf16[g_idx0]);

                uint32_t packed1 = 0u;
                float scale1 = 0.0f;
                if (valid1) {
                    size_t g_idx1 = row_group_base1 + static_cast<size_t>(g);
                    packed1 = qdata_u32[g_idx1 * 4 + word_in_group];
                    scale1 = bf16_to_f32_fast(scales_bf16[g_idx1]);
                }

                float g_acc0 = 0.0f;
                float g_acc1 = 0.0f;
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t ap = a_pairs[b];
                    float a0 = __uint_as_float((ap & 0xFFFFu) << 16);
                    float a1 = __uint_as_float(ap & 0xFFFF0000u);

                    uint32_t bv0 = (packed0 >> (b * 8)) & 0xFFu;
                    float q00 = static_cast<float>(static_cast<int>(bv0 & 0x0Fu) - 8);
                    float q01 = static_cast<float>(static_cast<int>((bv0 >> 4) & 0x0Fu) - 8);
                    g_acc0 = fmaf(q00, a0, g_acc0);
                    g_acc0 = fmaf(q01, a1, g_acc0);

                    if (valid1) {
                        uint32_t bv1 = (packed1 >> (b * 8)) & 0xFFu;
                        float q10 = static_cast<float>(static_cast<int>(bv1 & 0x0Fu) - 8);
                        float q11 = static_cast<float>(static_cast<int>((bv1 >> 4) & 0x0Fu) - 8);
                        g_acc1 = fmaf(q10, a0, g_acc1);
                        g_acc1 = fmaf(q11, a1, g_acc1);
                    }
                }
                acc0 = fmaf(g_acc0, scale0, acc0);
                if (valid1) {
                    acc1 = fmaf(g_acc1, scale1, acc1);
                }
            }
        }
    }

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    acc0 += __shfl_down(acc0, 16, 32);
    acc1 += __shfl_down(acc1, 16, 32);
    acc0 += __shfl_down(acc0, 8, 32);
    acc1 += __shfl_down(acc1, 8, 32);
    acc0 += __shfl_down(acc0, 4, 32);
    acc1 += __shfl_down(acc1, 4, 32);
    acc0 += __shfl_down(acc0, 2, 32);
    acc1 += __shfl_down(acc1, 2, 32);
    acc0 += __shfl_down(acc0, 1, 32);
    acc1 += __shfl_down(acc1, 1, 32);
    if (lane == 0) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(out_features);
        if (valid0) c_f32[row_off + static_cast<size_t>(out_col0)] = acc0;
        if (valid1) c_f32[row_off + static_cast<size_t>(out_col1)] = acc1;
    }
#else
    __shared__ float smem0[128];
    __shared__ float smem1[128];
    smem0[tid] = acc0;
    smem1[tid] = acc1;
    __syncthreads();
    for (int stride = 16; stride > 0; stride >>= 1) {
        if (lane < stride) {
            smem0[tid] += smem0[tid + stride];
            smem1[tid] += smem1[tid + stride];
        }
        __syncthreads();
    }
    if (lane == 0) {
        size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(out_features);
        if (valid0) c_f32[row_off + static_cast<size_t>(out_col0)] = smem0[tid];
        if (valid1) c_f32[row_off + static_cast<size_t>(out_col1)] = smem1[tid];
    }
#endif
}

// 8. Coalesced RDNA 4 Q4_0 -> BF16 weight dequantization for Tensor-Core prefill (M >= 4).
//    1 thread per uint32_t (8 nibbles -> 16-byte uint4 vectorized BF16 store).
__global__ void k_dequant_q4_to_bf16(
    const uint32_t* __restrict__ qdata_u32,
    const uint16_t* __restrict__ scales_bf16,
    uint4* __restrict__ out_u4,
    size_t total_words
) {
    size_t word_idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + threadIdx.x;
    if (word_idx >= total_words) return;
    size_t g_idx = word_idx >> 2;
    uint32_t packed = qdata_u32[word_idx];
    float scale = bf16_to_f32_fast(scales_bf16[g_idx]);

    uint32_t pairs[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint32_t bv = (packed >> (b * 8)) & 0xFFu;
        float w0 = static_cast<float>(static_cast<int>(bv & 0x0Fu) - 8) * scale;
        float w1 = static_cast<float>(static_cast<int>((bv >> 4) & 0x0Fu) - 8) * scale;
        uint32_t h0 = static_cast<uint32_t>(f32_to_bf16_rn(w0));
        uint32_t h1 = static_cast<uint32_t>(f32_to_bf16_rn(w1));
        pairs[b] = h0 | (h1 << 16);
    }
    out_u4[word_idx] = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
}

// 9. Shared-weight multi-row Q4_0 GEMV/GEMM for speculative verification (2..=8 rows):
//    a_bf16[rows, in_features] @ W_q4[out_features, in_features]^T -> c_f32[rows, out_features].
//    Each block keeps 8 output columns and up to 8 rows, loading every packed weight word
//    and scale ONCE per 8-row tile: a 1+gamma PLD batch reads the Q4 weights once instead
//    of once per row (the M>=4 dequant path instead writes + rereads full BF16 weights).
#define TC_Q4_MAX_ROWS 8

__global__ void k_q4_gemm_multirow_bf16_in_f32_out(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qdata_u32,
    const uint16_t* __restrict__ scales_bf16,
    float* __restrict__ c_f32,
    int rows,
    int out_features,
    int in_features
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int out_col0 = (blockIdx.x * 4 + warp_id) * 2;
    int out_col1 = out_col0 + 1;
    int row0 = blockIdx.y * TC_Q4_MAX_ROWS;

    bool valid0 = out_col0 < out_features;
    bool valid1 = out_col1 < out_features;
    bool row_valid[TC_Q4_MAX_ROWS];
    float acc0[TC_Q4_MAX_ROWS];
    float acc1[TC_Q4_MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
        row_valid[r] = valid0 && ((row0 + r) < rows);
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
    }

    if (valid0) {
        int groups_per_row = in_features >> 5;
        int sub_group = lane >> 2;
        int word_in_group = lane & 3;
        size_t row_group_base0 = static_cast<size_t>(out_col0) * static_cast<size_t>(groups_per_row);
        size_t row_group_base1 = static_cast<size_t>(out_col1) * static_cast<size_t>(groups_per_row);

        for (int g_base = 0; g_base < groups_per_row; g_base += 8) {
            int g = g_base + sub_group;
            if (g < groups_per_row) {
                size_t g_idx0 = row_group_base0 + static_cast<size_t>(g);
                uint32_t packed0 = qdata_u32[g_idx0 * 4 + word_in_group];
                float scale0 = bf16_to_f32_fast(scales_bf16[g_idx0]);

                uint32_t packed1 = 0u;
                float scale1 = 0.0f;
                if (valid1) {
                    size_t g_idx1 = row_group_base1 + static_cast<size_t>(g);
                    packed1 = qdata_u32[g_idx1 * 4 + word_in_group];
                    scale1 = bf16_to_f32_fast(scales_bf16[g_idx1]);
                }

                #pragma unroll
                for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
                    if (!row_valid[r]) continue;
                    const uint16_t* a_row =
                        a_bf16 + static_cast<size_t>(row0 + r) * static_cast<size_t>(in_features);
                    uint4 av = *reinterpret_cast<const uint4*>(
                        a_row + static_cast<size_t>(g) * 32 + static_cast<size_t>(word_in_group) * 8
                    );
                    uint32_t a_pairs[4] = {av.x, av.y, av.z, av.w};
                    float g_acc0 = 0.0f;
                    float g_acc1 = 0.0f;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        uint32_t ap = a_pairs[b];
                        float a0 = __uint_as_float((ap & 0xFFFFu) << 16);
                        float a1 = __uint_as_float(ap & 0xFFFF0000u);

                        uint32_t bv0 = (packed0 >> (b * 8)) & 0xFFu;
                        float q00 = static_cast<float>(static_cast<int>(bv0 & 0x0Fu) - 8);
                        float q01 = static_cast<float>(static_cast<int>((bv0 >> 4) & 0x0Fu) - 8);
                        g_acc0 = fmaf(q00, a0, g_acc0);
                        g_acc0 = fmaf(q01, a1, g_acc0);

                        if (valid1) {
                            uint32_t bv1 = (packed1 >> (b * 8)) & 0xFFu;
                            float q10 = static_cast<float>(static_cast<int>(bv1 & 0x0Fu) - 8);
                            float q11 = static_cast<float>(static_cast<int>((bv1 >> 4) & 0x0Fu) - 8);
                            g_acc1 = fmaf(q10, a0, g_acc1);
                            g_acc1 = fmaf(q11, a1, g_acc1);
                        }
                    }
                    acc0[r] = fmaf(g_acc0, scale0, acc0[r]);
                    if (valid1) {
                        acc1[r] = fmaf(g_acc1, scale1, acc1[r]);
                    }
                }
            }
        }
    }

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    #pragma unroll
    for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
        if (!row_valid[r]) continue;
        acc0[r] += __shfl_down(acc0[r], 16, 32);
        acc1[r] += __shfl_down(acc1[r], 16, 32);
        acc0[r] += __shfl_down(acc0[r], 8, 32);
        acc1[r] += __shfl_down(acc1[r], 8, 32);
        acc0[r] += __shfl_down(acc0[r], 4, 32);
        acc1[r] += __shfl_down(acc1[r], 4, 32);
        acc0[r] += __shfl_down(acc0[r], 2, 32);
        acc1[r] += __shfl_down(acc1[r], 2, 32);
        acc0[r] += __shfl_down(acc0[r], 1, 32);
        acc1[r] += __shfl_down(acc1[r], 1, 32);
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
            if (!row_valid[r]) continue;
            size_t row_off = static_cast<size_t>(row0 + r) * static_cast<size_t>(out_features);
            if (valid0) c_f32[row_off + static_cast<size_t>(out_col0)] = acc0[r];
            if (valid1) c_f32[row_off + static_cast<size_t>(out_col1)] = acc1[r];
        }
    }
#else
    __shared__ float smem0[TC_Q4_MAX_ROWS][128];
    __shared__ float smem1[TC_Q4_MAX_ROWS][128];
    #pragma unroll
    for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
        smem0[r][tid] = acc0[r];
        smem1[r][tid] = acc1[r];
    }
    __syncthreads();
    for (int stride = 16; stride > 0; stride >>= 1) {
        #pragma unroll
        for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
            if (lane < stride) {
                smem0[r][tid] += smem0[r][tid + stride];
                smem1[r][tid] += smem1[r][tid + stride];
            }
        }
        __syncthreads();
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < TC_Q4_MAX_ROWS; ++r) {
            if (!row_valid[r]) continue;
            size_t row_off = static_cast<size_t>(row0 + r) * static_cast<size_t>(out_features);
            if (valid0) c_f32[row_off + static_cast<size_t>(out_col0)] = smem0[r][tid];
            if (valid1) c_f32[row_off + static_cast<size_t>(out_col1)] = smem1[r][tid];
        }
    }
#endif
}

// 9b. Wide-batch (9..=32 rows) Q4_0 GEMM: 1 output col per warp x 16 rows per tile.
//     Unpacks the 8 Q4 nibbles ONCE per weight word and reuses them across all 16 rows
//     (zero BF16 VRAM dequant bounce; 7.2x less VRAM traffic per token than dequant + rocBLAS!).
#define TC_Q4_WIDE_ROWS 16

__global__ void k_q4_gemm_wide16_bf16_in_f32_out(
    const uint16_t* __restrict__ a_bf16,
    const uint32_t* __restrict__ qdata_u32,
    const uint16_t* __restrict__ scales_bf16,
    float* __restrict__ c_f32,
    int rows,
    int out_features,
    int in_features
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int out_col = blockIdx.x * 4 + warp_id;
    int row0 = blockIdx.y * TC_Q4_WIDE_ROWS;
    bool valid = out_col < out_features;

    bool row_valid[TC_Q4_WIDE_ROWS];
    float acc[TC_Q4_WIDE_ROWS];
    #pragma unroll
    for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
        row_valid[r] = valid && ((row0 + r) < rows);
        acc[r] = 0.0f;
    }

    if (valid) {
        int groups_per_row = in_features >> 5;
        int sub_group = lane >> 2;
        int word_in_group = lane & 3;
        size_t row_group_base = static_cast<size_t>(out_col) * static_cast<size_t>(groups_per_row);

        for (int g_base = 0; g_base < groups_per_row; g_base += 8) {
            int g = g_base + sub_group;
            if (g < groups_per_row) {
                size_t g_idx = row_group_base + static_cast<size_t>(g);
                uint32_t packed = qdata_u32[g_idx * 4 + word_in_group];
                float scale = bf16_to_f32_fast(scales_bf16[g_idx]);

                // Unpack and pre-scale the 8 Q4 weights ONCE for all 16 rows!
                float w[8];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    uint32_t bv = (packed >> (b * 8)) & 0xFFu;
                    w[b * 2 + 0] = static_cast<float>(static_cast<int>(bv & 0x0Fu) - 8) * scale;
                    w[b * 2 + 1] = static_cast<float>(static_cast<int>((bv >> 4) & 0x0Fu) - 8) * scale;
                }

                size_t col_off = static_cast<size_t>(g) * 32 + static_cast<size_t>(word_in_group) * 8;
                #pragma unroll
                for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
                    if (!row_valid[r]) continue;
                    const uint16_t* a_row =
                        a_bf16 + static_cast<size_t>(row0 + r) * static_cast<size_t>(in_features);
                    uint4 av = *reinterpret_cast<const uint4*>(a_row + col_off);
                    uint32_t ap0 = av.x, ap1 = av.y, ap2 = av.z, ap3 = av.w;
                    float sum = acc[r];
                    sum = fmaf(w[0], __uint_as_float((ap0 & 0xFFFFu) << 16), sum);
                    sum = fmaf(w[1], __uint_as_float(ap0 & 0xFFFF0000u), sum);
                    sum = fmaf(w[2], __uint_as_float((ap1 & 0xFFFFu) << 16), sum);
                    sum = fmaf(w[3], __uint_as_float(ap1 & 0xFFFF0000u), sum);
                    sum = fmaf(w[4], __uint_as_float((ap2 & 0xFFFFu) << 16), sum);
                    sum = fmaf(w[5], __uint_as_float(ap2 & 0xFFFF0000u), sum);
                    sum = fmaf(w[6], __uint_as_float((ap3 & 0xFFFFu) << 16), sum);
                    sum = fmaf(w[7], __uint_as_float(ap3 & 0xFFFF0000u), sum);
                    acc[r] = sum;
                }
            }
        }
    }

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    #pragma unroll
    for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
        if (!row_valid[r]) continue;
        acc[r] += __shfl_down(acc[r], 16, 32);
        acc[r] += __shfl_down(acc[r], 8, 32);
        acc[r] += __shfl_down(acc[r], 4, 32);
        acc[r] += __shfl_down(acc[r], 2, 32);
        acc[r] += __shfl_down(acc[r], 1, 32);
    }
    if (lane == 0 && valid) {
        #pragma unroll
        for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
            if (!row_valid[r]) continue;
            size_t row_off = static_cast<size_t>(row0 + r) * static_cast<size_t>(out_features);
            c_f32[row_off + static_cast<size_t>(out_col)] = acc[r];
        }
    }
#else
    __shared__ float smem[TC_Q4_WIDE_ROWS][128];
    #pragma unroll
    for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
        smem[r][tid] = acc[r];
    }
    __syncthreads();
    for (int stride = 16; stride > 0; stride >>= 1) {
        if (lane < stride) {
            #pragma unroll
            for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
                smem[r][tid] += smem[r][tid + stride];
            }
        }
        __syncthreads();
    }
    if (lane == 0 && valid) {
        #pragma unroll
        for (int r = 0; r < TC_Q4_WIDE_ROWS; ++r) {
            if (!row_valid[r]) continue;
            size_t row_off = static_cast<size_t>(row0 + r) * static_cast<size_t>(out_features);
            c_f32[row_off + static_cast<size_t>(out_col)] = smem[r][tid];
        }
    }
#endif
}

// 11. BF16 -> F32 cast for device-resident expert GEMMs (single-slot fast path).
__global__ void k_cast_bf16_to_f32(const uint16_t* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = bf16_to_f32_fast(in[i]);
    }
}

// 12. Strided residual add: dst[r * dst_stride + c] += src[r * cols + c] (for pre-RoPE q_experts).
__global__ void k_add_strided_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int rows,
    int cols,
    int dst_stride
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        int c = idx % cols;
        dst[static_cast<size_t>(r) * static_cast<size_t>(dst_stride) + static_cast<size_t>(c)] += src[idx];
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
    if (q_rows <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) return 0;
    dim3 grid(q_rows, num_q_heads);
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    if (head_dim == 128 && tc_is_wave32()) {
        hipLaunchKernelGGL(
            k_gqa_sdpa_hd128_wave32,
            grid,
            dim3(32),
            0,
            s,
            q, k_cache, v_cache, out_bf16,
            host_kv_len, host_start_pos, d_pos_len,
            num_q_heads, num_kv_heads
        );
        return static_cast<int>(hipGetLastError());
    }
    int threads = next_pow2_clamped(head_dim);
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

int tc_q4_gemm_bf16_in_f32_out(
    const uint16_t* a_bf16,
    const uint8_t* qdata,
    const uint16_t* scales_bf16,
    float* c_f32,
    int rows,
    int out_features,
    int in_features,
    void* stream_ptr
) {
    if (rows <= 0 || out_features <= 0 || in_features <= 0 || (in_features & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    int blocks_x = (out_features + 7) / 8;
    dim3 grid(blocks_x, rows);
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        k_q4_gemm_bf16_in_f32_out,
        grid,
        dim3(128),
        0,
        s,
        a_bf16,
        reinterpret_cast<const uint32_t*>(qdata),
        scales_bf16,
        c_f32,
        rows,
        out_features,
        in_features
    );
    return static_cast<int>(hipGetLastError());
}

int tc_q4_gemm_multirow_bf16_in_f32_out(
    const uint16_t* a_bf16,
    const uint8_t* qdata,
    const uint16_t* scales_bf16,
    float* c_f32,
    int rows,
    int out_features,
    int in_features,
    void* stream_ptr
) {
    if (rows <= 0 || out_features <= 0 || in_features <= 0 || (in_features & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    if (rows > TC_Q4_MAX_ROWS) {
        int blocks_x = (out_features + 3) / 4;
        int blocks_y = (rows + TC_Q4_WIDE_ROWS - 1) / TC_Q4_WIDE_ROWS;
        hipLaunchKernelGGL(
            k_q4_gemm_wide16_bf16_in_f32_out,
            dim3(blocks_x, blocks_y),
            dim3(128),
            0,
            s,
            a_bf16,
            reinterpret_cast<const uint32_t*>(qdata),
            scales_bf16,
            c_f32,
            rows,
            out_features,
            in_features
        );
        return static_cast<int>(hipGetLastError());
    }
    int blocks_x = (out_features + 7) / 8;
    int blocks_y = (rows + TC_Q4_MAX_ROWS - 1) / TC_Q4_MAX_ROWS;
    hipLaunchKernelGGL(
        k_q4_gemm_multirow_bf16_in_f32_out,
        dim3(blocks_x, blocks_y),
        dim3(128),
        0,
        s,
        a_bf16,
        reinterpret_cast<const uint32_t*>(qdata),
        scales_bf16,
        c_f32,
        rows,
        out_features,
        in_features
    );
    return static_cast<int>(hipGetLastError());
}

int tc_dequant_q4_to_bf16(
    const uint8_t* qdata,
    const uint16_t* scales_bf16,
    uint16_t* out_bf16,
    int out_features,
    int in_features,
    void* stream_ptr
) {
    if (out_features <= 0 || in_features <= 0 || (in_features & 31) != 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    size_t total_words = static_cast<size_t>(out_features) * static_cast<size_t>(in_features >> 3);
    int threads = 256;
    unsigned int blocks = static_cast<unsigned int>((total_words + threads - 1) / threads);
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        k_dequant_q4_to_bf16,
        dim3(blocks),
        dim3(threads),
        0,
        s,
        reinterpret_cast<const uint32_t*>(qdata),
        scales_bf16,
        reinterpret_cast<uint4*>(out_bf16),
        total_words
    );
    return static_cast<int>(hipGetLastError());
}

int tc_cast_bf16_to_f32(
    const uint16_t* in,
    float* out,
    int n,
    void* stream_ptr
) {
    if (n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    int threads = 256;
    int blocks = (n + threads - 1) / threads;
    hipLaunchKernelGGL(k_cast_bf16_to_f32, dim3(blocks), dim3(threads), 0, s, in, out, n);
    return static_cast<int>(hipGetLastError());
}

int tc_argmax_f32_rows(
    const float* logits,
    int rows,
    int n,
    uint32_t* out_idx,
    void* stream_ptr
) {
    if (rows <= 0 || n <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(k_argmax_f32_rows, dim3(rows), dim3(256), 0, s, logits, n, out_idx);
    return static_cast<int>(hipGetLastError());
}

int tc_add_strided_f32(
    float* dst,
    const float* src,
    int rows,
    int cols,
    int dst_stride,
    void* stream_ptr
) {
    int total = rows * cols;
    if (total <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    int threads = 256;
    int blocks = (total + threads - 1) / threads;
    hipLaunchKernelGGL(k_add_strided_f32, dim3(blocks), dim3(threads), 0, s, dst, src, rows, cols, dst_stride);
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// 10. Batched (B independent sequences) fused SplitQKV + RoPE + KV-cache append.
// Layout of k_cache/v_cache: [B, max_seq, kv_dim]. Each sequence b uses position d_batch_pos[b].
__global__ void k_split_qkv_rope_append_kv_batched(
    const float* __restrict__ qkv,
    float* __restrict__ q_out,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int batch,
    int max_seq,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_slot_ids,
    int use_rope,
    float theta
) {
    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;
    int total_qkv = q_dim + 2 * kv_dim;
    int half = head_dim / 2;

    int q_work = batch * num_q_heads * half;
    int k_work = batch * num_kv_heads * half;
    int total_work = q_work + 2 * k_work;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_work) return;

    if (idx < q_work) {
        int i = idx % half;
        int tmp = idx / half;
        int h = tmp % num_q_heads;
        int b = tmp / num_q_heads;
        int pos = d_batch_pos[b];
        if (pos < 0 || pos >= max_seq) return;

        size_t src_base = static_cast<size_t>(b) * total_qkv + static_cast<size_t>(h) * head_dim;
        size_t dst_base = static_cast<size_t>(b) * q_dim + static_cast<size_t>(h) * head_dim;
        float x0 = qkv[src_base + i];
        float x1 = qkv[src_base + i + half];
        if (use_rope) {
            float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float s, c;
            __sincosf(static_cast<float>(pos) * freq, &s, &c);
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
        int b = tmp / num_kv_heads;
        int pos = d_batch_pos[b];
        if (pos < 0 || pos >= max_seq) return;

        size_t src_base = static_cast<size_t>(b) * total_qkv + q_dim + static_cast<size_t>(h) * head_dim;
        int slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
        if (slot < 0) return;
        size_t slot_base = (static_cast<size_t>(slot) * max_seq + static_cast<size_t>(pos)) * kv_dim;
        size_t dst_base = slot_base + static_cast<size_t>(h) * head_dim;
        float x0 = qkv[src_base + i];
        float x1 = qkv[src_base + i + half];
        if (use_rope) {
            float freq = 1.0f / powf(theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
            float s, c;
            __sincosf(static_cast<float>(pos) * freq, &s, &c);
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
        int b = tmp / num_kv_heads;
        int pos = d_batch_pos[b];
        if (pos < 0 || pos >= max_seq) return;

        size_t src_base = static_cast<size_t>(b) * total_qkv + q_dim + kv_dim + static_cast<size_t>(h) * head_dim;
        int slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
        if (slot < 0) return;
        size_t slot_base = (static_cast<size_t>(slot) * max_seq + static_cast<size_t>(pos)) * kv_dim;
        size_t dst_base = slot_base + static_cast<size_t>(h) * head_dim;
        v_cache[dst_base + i] = qkv[src_base + i];
        v_cache[dst_base + i + half] = qkv[src_base + i + half];
    }
}

// 11. Batched (B independent sequences) GQA Online-Softmax SDPA -> BF16 output.
__global__ void k_gqa_sdpa_f32_to_bf16_batched(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    uint16_t* __restrict__ out_bf16,
    int max_seq,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_slot_ids,
    int num_q_heads,
    int num_kv_heads,
    int head_dim
) {
    __shared__ float smem[256];
    int b = blockIdx.x;
    int qh = blockIdx.y;
    int tid = threadIdx.x;

    int group_size = num_q_heads / (num_kv_heads > 0 ? num_kv_heads : 1);
    if (group_size < 1) group_size = 1;
    int kvh = qh / group_size;

    int q_dim = num_q_heads * head_dim;
    int kv_dim = num_kv_heads * head_dim;

    int pos = d_batch_pos[b];
    if (pos < 0 || pos >= max_seq) {
        if (tid < head_dim) {
            out_bf16[static_cast<size_t>(b) * q_dim + static_cast<size_t>(qh) * head_dim + tid] = 0;
        }
        return;
    }

    float q_val = (tid < head_dim)
        ? q[static_cast<size_t>(b) * q_dim + static_cast<size_t>(qh) * head_dim + tid]
        : 0.0f;
    float inv_sqrt_d = rsqrtf(static_cast<float>(head_dim));
    int slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    if (slot < 0) {
        if (tid < head_dim) {
            out_bf16[static_cast<size_t>(b) * q_dim + static_cast<size_t>(qh) * head_dim + tid] = 0;
        }
        return;
    }
    size_t slot_origin = static_cast<size_t>(slot) * max_seq * kv_dim;

    int max_j = pos + 1;
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc = 0.0f;

    for (int j = 0; j < max_j; ++j) {
        size_t kv_base = slot_origin + static_cast<size_t>(j) * kv_dim + static_cast<size_t>(kvh) * head_dim;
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
        out_bf16[static_cast<size_t>(b) * q_dim + static_cast<size_t>(qh) * head_dim + tid] =
            f32_to_bf16_rn(out_val);
    }
}

// 11b. Zero-barrier Wave32 float4 Batched GQA SDPA for head_dim == 128.
__global__ void k_gqa_sdpa_hd128_wave32_batched(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    uint16_t* __restrict__ out_bf16,
    int max_seq,
    const int32_t* __restrict__ d_batch_pos,
    const int32_t* __restrict__ d_slot_ids,
    int num_q_heads,
    int num_kv_heads
) {
    int b = blockIdx.x;
    int qh = blockIdx.y;
    int lane = threadIdx.x; // 0..31

    int group_size = num_q_heads / (num_kv_heads > 0 ? num_kv_heads : 1);
    if (group_size < 1) group_size = 1;
    int kvh = qh / group_size;

    int q_dim = num_q_heads * 128;
    int kv_dim = num_kv_heads * 128;

    int pos = d_batch_pos[b];
    size_t out_base = static_cast<size_t>(b) * q_dim + static_cast<size_t>(qh) * 128 + lane * 4;
    if (pos < 0 || pos >= max_seq) {
        out_bf16[out_base + 0] = 0;
        out_bf16[out_base + 1] = 0;
        out_bf16[out_base + 2] = 0;
        out_bf16[out_base + 3] = 0;
        return;
    }

    float4 qv = reinterpret_cast<const float4*>(
        q + static_cast<size_t>(b) * q_dim + static_cast<size_t>(qh) * 128
    )[lane];
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    int slot = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    if (slot < 0) {
        out_bf16[out_base + 0] = 0;
        out_bf16[out_base + 1] = 0;
        out_bf16[out_base + 2] = 0;
        out_bf16[out_base + 3] = 0;
        return;
    }
    size_t slot_origin = static_cast<size_t>(slot) * max_seq * kv_dim;

    int max_j = pos + 1;
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int j = 0; j < max_j; ++j) {
        size_t kv_base = slot_origin + static_cast<size_t>(j) * kv_dim + static_cast<size_t>(kvh) * 128;
        float4 kv = reinterpret_cast<const float4*>(k_cache + kv_base)[lane];
        float dot = qv.x * kv.x + qv.y * kv.y + qv.z * kv.z + qv.w * kv.w;
        dot += __shfl_xor(dot, 16, 32);
        dot += __shfl_xor(dot, 8, 32);
        dot += __shfl_xor(dot, 4, 32);
        dot += __shfl_xor(dot, 2, 32);
        dot += __shfl_xor(dot, 1, 32);
        float score = dot * INV_SQRT_128;

        float new_max = fmaxf(running_max, score);
        float alpha = (running_max == -INFINITY) ? 0.0f : expf(running_max - new_max);
        float p = expf(score - new_max);
        running_sum = running_sum * alpha + p;

        float4 vv = reinterpret_cast<const float4*>(v_cache + kv_base)[lane];
        acc.x = acc.x * alpha + p * vv.x;
        acc.y = acc.y * alpha + p * vv.y;
        acc.z = acc.z * alpha + p * vv.z;
        acc.w = acc.w * alpha + p * vv.w;
        running_max = new_max;
    }

    float inv_sum = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
    out_bf16[out_base + 0] = f32_to_bf16_rn(acc.x * inv_sum);
    out_bf16[out_base + 1] = f32_to_bf16_rn(acc.y * inv_sum);
    out_bf16[out_base + 2] = f32_to_bf16_rn(acc.z * inv_sum);
    out_bf16[out_base + 3] = f32_to_bf16_rn(acc.w * inv_sum);
}

extern "C" {

int tc_split_qkv_rope_append_kv_batched(
    const float* qkv,
    float* q_out,
    float* k_cache,
    float* v_cache,
    int batch,
    int max_seq,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    const int32_t* d_batch_pos,
    const int32_t* d_slot_ids,
    int use_rope,
    float theta,
    void* stream_ptr
) {
    if (batch <= 0 || num_q_heads <= 0 || num_kv_heads <= 0) return 0;
    if (head_dim <= 0 || (head_dim & 1) != 0) return static_cast<int>(hipErrorInvalidValue);
    int half = head_dim / 2;
    int total_work = batch * (num_q_heads + 2 * num_kv_heads) * half;
    if (total_work <= 0) return 0;
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    int threads = 256;
    int blocks = (total_work + threads - 1) / threads;
    hipLaunchKernelGGL(
        k_split_qkv_rope_append_kv_batched,
        dim3(blocks),
        dim3(threads),
        0,
        s,
        qkv, q_out, k_cache, v_cache,
        batch, max_seq, num_q_heads, num_kv_heads, head_dim,
        d_batch_pos, d_slot_ids, use_rope, theta
    );
    return static_cast<int>(hipGetLastError());
}

int tc_gqa_sdpa_f32_to_bf16_batched(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    uint16_t* out_bf16,
    int batch,
    int max_seq,
    const int32_t* d_batch_pos,
    const int32_t* d_slot_ids,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    void* stream_ptr
) {
    if (batch <= 0 || num_q_heads <= 0) return 0;
    if (head_dim <= 0 || head_dim > 256 || num_kv_heads <= 0) {
        return static_cast<int>(hipErrorInvalidValue);
    }
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    if (head_dim == 128 && tc_is_wave32()) {
        hipLaunchKernelGGL(
            k_gqa_sdpa_hd128_wave32_batched,
            dim3(batch, num_q_heads),
            dim3(32),
            0,
            s,
            q, k_cache, v_cache, out_bf16,
            max_seq, d_batch_pos, d_slot_ids, num_q_heads, num_kv_heads
        );
        return static_cast<int>(hipGetLastError());
    }
    int threads = 1;
    while (threads < head_dim && threads < 256) threads <<= 1;
    hipLaunchKernelGGL(
        k_gqa_sdpa_f32_to_bf16_batched,
        dim3(batch, num_q_heads),
        dim3(threads),
        0,
        s,
        q, k_cache, v_cache, out_bf16,
        max_seq, d_batch_pos, d_slot_ids, num_q_heads, num_kv_heads, head_dim
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// 14. Fused GPU Softmax + Cross-Entropy NLL + BF16 Gradient:
//     grad_bf16[row, j] = f32_to_bf16(softmax(logits[row])[j] - (j == targets[row] ? 1 : 0))
//     out_nll[row]      = -log(softmax(logits[row])[targets[row]])
// Eliminates D2H logit copies, CPU exp() loops, and H2D grad uploads (~60x faster LoRA backward).
__global__ void k_cross_entropy_grad_f32_to_bf16(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    uint16_t* __restrict__ grad_bf16,
    float* __restrict__ out_nll,
    int vocab
) {
    __shared__ float smem[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* l_row = logits + static_cast<size_t>(row) * vocab;
    uint16_t* g_row = grad_bf16 ? (grad_bf16 + static_cast<size_t>(row) * vocab) : nullptr;
    int tgt = targets[row];
    if (tgt < 0 || tgt >= vocab) {
        if (tid == 0) out_nll[row] = 0.0f;
        if (g_row != nullptr) {
            for (int j = tid; j < vocab; j += blockDim.x) g_row[j] = 0u;
        }
        return;
    }

    float max_val = -INFINITY;
    for (int j = tid; j < vocab; j += blockDim.x) {
        float v = l_row[j];
        if (isnan(v) || v > max_val) max_val = v;
    }
    smem[tid] = max_val;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float b = smem[tid + stride];
            if (isnan(b) || (!isnan(smem[tid]) && b > smem[tid])) {
                smem[tid] = b;
            }
        }
        __syncthreads();
    }
    max_val = smem[0];
    __syncthreads();

    float sum_exp = 0.0f;
    for (int j = tid; j < vocab; j += blockDim.x) {
        sum_exp += expf(l_row[j] - max_val);
    }
    smem[tid] = sum_exp;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    float s_raw = smem[0];
    sum_exp = isnan(s_raw) ? s_raw : fmaxf(s_raw, 1e-30f);
    float inv_sum = 1.0f / sum_exp;
    if (tid == 0) {
        out_nll[row] = -(l_row[tgt] - max_val - logf(sum_exp));
    }

    if (g_row != nullptr) {
        for (int j = tid; j < vocab; j += blockDim.x) {
            float p = expf(l_row[j] - max_val) * inv_sum;
            float g = (j == tgt) ? (p - 1.0f) : p;
            g_row[j] = f32_to_bf16_rn(g);
        }
    }
}

// 15. Fused GPU SwiGLU backward -> BF16 [rows, 2 * inter] in VRAM (eliminates d_act D2H, CPU exp(), d_gate_up H2D).
__global__ void k_swiglu_backward_f32_to_bf16(
    const float* __restrict__ d_act,
    const float* __restrict__ gate_up,
    uint16_t* __restrict__ d_gate_up_bf16,
    int rows,
    int inter
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    size_t inter_sz = static_cast<size_t>(inter);
    size_t total = static_cast<size_t>(rows) * inter_sz;
    if (idx >= total) return;
    size_t r = idx / inter_sz;
    size_t j = idx % inter_sz;
    size_t gu_off = r * (inter_sz * 2);
    float g = gate_up[gu_off + j];
    float u = gate_up[gu_off + inter_sz + j];
    float silu, d_silu;
    if (isinf(g)) {
        silu = (g > 0.0f) ? INFINITY : 0.0f;
        d_silu = (g > 0.0f) ? 1.0f : 0.0f;
    } else {
        float sig = 1.0f / (1.0f + expf(-g));
        silu = g * sig;
        d_silu = sig * (1.0f + g * (1.0f - sig));
    }
    float da = d_act[r * inter_sz + j];
    d_gate_up_bf16[gu_off + j] = f32_to_bf16_rn(da * u * d_silu);
    d_gate_up_bf16[gu_off + inter_sz + j] = f32_to_bf16_rn(da * silu);
}

extern "C" {

int tc_cross_entropy_grad_f32_to_bf16(
    const float* logits,
    const int32_t* targets,
    uint16_t* grad_bf16,
    float* out_nll,
    int rows,
    int vocab,
    void* stream_ptr
) {
    if (rows == 0) return 0;
    if (rows < 0 || vocab <= 0) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        k_cross_entropy_grad_f32_to_bf16,
        dim3(rows),
        dim3(256),
        0,
        s,
        logits, targets, grad_bf16, out_nll, vocab
    );
    return static_cast<int>(hipGetLastError());
}

int tc_swiglu_backward_f32_to_bf16(
    const float* d_act,
    const float* gate_up,
    uint16_t* d_gate_up_bf16,
    int rows,
    int inter,
    void* stream_ptr
) {
    if (rows == 0) return 0;
    if (rows < 0 || inter <= 0) return static_cast<int>(hipErrorInvalidValue);
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(inter);
    size_t threads = 256;
    size_t blocks = (total + threads - 1) / threads;
    if (blocks > 0x7fffffffu) return static_cast<int>(hipErrorInvalidValue);
    hipStream_t s = static_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        k_swiglu_backward_f32_to_bf16,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(static_cast<unsigned int>(threads)),
        0,
        s,
        d_act, gate_up, d_gate_up_bf16, rows, inter
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

// 16. GPU-resident backward utility kernels (zero PCIe bounce during top-K LoRA training).
__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    if (i < n) {
        dst[i] = f32_to_bf16_rn(src[i]);
    }
}

__global__ void k_bf16_to_f32_offset(
    const uint16_t* __restrict__ src,
    float* __restrict__ dst,
    size_t elem_offset,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    if (i < n) {
        uint32_t bits = static_cast<uint32_t>(src[elem_offset + i]) << 16;
        float val;
        memcpy(&val, &bits, sizeof(val));
        dst[i] = val;
    }
}

__global__ void k_sub_f32_offset(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    size_t elem_offset,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    if (i < n) {
        out[i] = a[elem_offset + i] - b[elem_offset + i];
    }
}

__global__ void k_scale_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    float scale,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) + static_cast<size_t>(threadIdx.x);
    if (i < n) {
        dst[i] = src[i] * scale;
    }
}

__global__ void k_rms_norm_backward_f32(
    const float* __restrict__ d_y,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ dst_dx,
    int d,
    float eps,
    int add_to_dst
) {
    __shared__ double smem_sq[256];
    __shared__ double smem_dot[256];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    size_t base = static_cast<size_t>(row) * static_cast<size_t>(d);
    const float* dy_row = d_y + base;
    const float* x_row = x + base;
    float* out_row = dst_dx + base;

    double local_sq = 0.0;
    double local_dot = 0.0;
    for (int i = tid; i < d; i += blockDim.x) {
        double xv = static_cast<double>(x_row[i]);
        double dyv = static_cast<double>(dy_row[i]);
        double wv = static_cast<double>(w[i]);
        local_sq += xv * xv;
        local_dot += dyv * wv * xv;
    }
    smem_sq[tid] = local_sq;
    smem_dot[tid] = local_dot;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem_sq[tid] += smem_sq[tid + stride];
            smem_dot[tid] += smem_dot[tid + stride];
        }
        __syncthreads();
    }
    double mean_sq = smem_sq[0] / static_cast<double>(d);
    double inv_rms = rsqrt(mean_sq + static_cast<double>(eps));
    double coeff = (smem_dot[0] * inv_rms * inv_rms) / static_cast<double>(d);

    for (int i = tid; i < d; i += blockDim.x) {
        double g = inv_rms * (static_cast<double>(dy_row[i]) * static_cast<double>(w[i])
                              - static_cast<double>(x_row[i]) * coeff);
        if (add_to_dst) {
            out_row[i] += static_cast<float>(g);
        } else {
            out_row[i] = static_cast<float>(g);
        }
    }
}

__global__ void k_scale_rows_f32(
    const float* __restrict__ src,
    const float* __restrict__ row_scales,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        size_t r = idx / static_cast<size_t>(cols);
        dst[idx] = src[idx] * row_scales[r];
    }
}

__device__ __forceinline__ uint64_t tc_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_sample_top_p_rows_f32(
    const float* __restrict__ logits,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const uint64_t* __restrict__ seeds,
    uint32_t* __restrict__ out_ids,
    int rows,
    int vocab
) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    const float* row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);

    __shared__ float s_max[256];
    __shared__ uint32_t s_idx[256];
    __shared__ int s_nan[256];

    float local_max = -INFINITY;
    uint32_t local_idx = 0;
    int local_nan = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row_ptr[i];
        if (isnan(v)) {
            local_nan = 1;
        } else if (v > local_max || (v == local_max && static_cast<uint32_t>(i) < local_idx)) {
            local_max = v;
            local_idx = static_cast<uint32_t>(i);
        }
    }
    s_max[tid] = local_max;
    s_idx[tid] = local_idx;
    s_nan[tid] = local_nan;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_nan[tid] |= s_nan[tid + stride];
            float rhs = s_max[tid + stride];
            uint32_t ridx = s_idx[tid + stride];
            if (rhs > s_max[tid] || (rhs == s_max[tid] && ridx < s_idx[tid])) {
                s_max[tid] = rhs;
                s_idx[tid] = ridx;
            }
        }
        __syncthreads();
    }

    if (s_nan[0]) {
        if (tid == 0) out_ids[row] = UINT32_MAX;
        return;
    }

    float temp = temps[row];
    float top_p = top_ps[row];
    if (temp <= 0.0f || top_p <= 0.0f) {
        if (tid == 0) out_ids[row] = s_idx[0];
        return;
    }
    if (top_p > 1.0f) top_p = 1.0f;
    float max_val = s_max[0];
    float inv_temp = 1.0f / temp;

    __shared__ double s_sum[256];
    double local_sum = 0.0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        local_sum += exp(static_cast<double>((row_ptr[i] - max_val) * inv_temp));
    }
    s_sum[tid] = local_sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) s_sum[tid] += s_sum[tid + stride];
        __syncthreads();
    }
    double total_sum = s_sum[0];
    if (!(total_sum > 0.0) || !isfinite(total_sum)) {
        if (tid == 0) out_ids[row] = s_idx[0];
        return;
    }

    __shared__ float cand_p[256];
    __shared__ uint32_t cand_id[256];
    __shared__ int cand_cnt;
    if (tid == 0) cand_cnt = 0;
    __syncthreads();

    double inv_total = 1.0 / total_sum;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float p = static_cast<float>(exp(static_cast<double>((row_ptr[i] - max_val) * inv_temp)) * inv_total);
        if (p >= 1e-3f) {
            int pos = atomicAdd(&cand_cnt, 1);
            if (pos < 256) {
                cand_p[pos] = p;
                cand_id[pos] = static_cast<uint32_t>(i);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n = cand_cnt < 256 ? cand_cnt : 256;
        if (n <= 0) {
            out_ids[row] = s_idx[0];
            return;
        }
        for (int i = 1; i < n; ++i) {
            float kp = cand_p[i];
            uint32_t kid = cand_id[i];
            int j = i - 1;
            while (j >= 0 && (cand_p[j] < kp || (cand_p[j] == kp && cand_id[j] > kid))) {
                cand_p[j + 1] = cand_p[j];
                cand_id[j + 1] = cand_id[j];
                --j;
            }
            cand_p[j + 1] = kp;
            cand_id[j + 1] = kid;
        }
        double cum = 0.0;
        int keep = 0;
        for (int i = 0; i < n; ++i) {
            cum += static_cast<double>(cand_p[i]);
            keep = i + 1;
            if (cum >= static_cast<double>(top_p)) break;
        }
        uint64_t r = tc_splitmix64(seeds[row]);
        double u = static_cast<double>(r >> 11) * (1.0 / 9007199254740992.0);
        double target = u * cum;
        double acc = 0.0;
        uint32_t chosen = cand_id[keep - 1];
        for (int i = 0; i < keep; ++i) {
            acc += static_cast<double>(cand_p[i]);
            if (acc >= target) {
                chosen = cand_id[i];
                break;
            }
        }
        out_ids[row] = chosen;
    }
}

extern "C" {

int tc_f32_to_bf16(const float* src, uint16_t* dst, int n, void* stream_ptr) {
    if (n == 0) return 0;
    if (n < 0) return static_cast<int>(hipErrorInvalidValue);
    size_t total = static_cast<size_t>(n);
    size_t blocks = (total + 255) / 256;
    hipLaunchKernelGGL(k_f32_to_bf16, dim3(static_cast<unsigned int>(blocks)), dim3(256), 0, static_cast<hipStream_t>(stream_ptr), src, dst, total);
    return static_cast<int>(hipGetLastError());
}

int tc_bf16_to_f32_offset(const uint16_t* src, float* dst, size_t elem_offset, int n, void* stream_ptr) {
    if (n == 0) return 0;
    if (n < 0) return static_cast<int>(hipErrorInvalidValue);
    size_t total = static_cast<size_t>(n);
    size_t blocks = (total + 255) / 256;
    hipLaunchKernelGGL(k_bf16_to_f32_offset, dim3(static_cast<unsigned int>(blocks)), dim3(256), 0, static_cast<hipStream_t>(stream_ptr), src, dst, elem_offset, total);
    return static_cast<int>(hipGetLastError());
}

int tc_sub_f32_offset(const float* a, const float* b, float* out, size_t elem_offset, int n, void* stream_ptr) {
    if (n == 0) return 0;
    if (n < 0) return static_cast<int>(hipErrorInvalidValue);
    size_t total = static_cast<size_t>(n);
    size_t blocks = (total + 255) / 256;
    hipLaunchKernelGGL(k_sub_f32_offset, dim3(static_cast<unsigned int>(blocks)), dim3(256), 0, static_cast<hipStream_t>(stream_ptr), a, b, out, elem_offset, total);
    return static_cast<int>(hipGetLastError());
}

int tc_scale_f32(const float* src, float* dst, float scale, int n, void* stream_ptr) {
    if (n == 0) return 0;
    if (n < 0) return static_cast<int>(hipErrorInvalidValue);
    size_t total = static_cast<size_t>(n);
    size_t blocks = (total + 255) / 256;
    hipLaunchKernelGGL(k_scale_f32, dim3(static_cast<unsigned int>(blocks)), dim3(256), 0, static_cast<hipStream_t>(stream_ptr), src, dst, scale, total);
    return static_cast<int>(hipGetLastError());
}

int tc_scale_rows_f32(
    const float* src,
    const float* row_scales,
    float* dst,
    int rows,
    int cols,
    void* stream_ptr
) {
    if (rows == 0 || cols == 0) return 0;
    if (rows < 0 || cols < 0) return static_cast<int>(hipErrorInvalidValue);
    size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    size_t blocks = (total + 255) / 256;
    hipLaunchKernelGGL(
        k_scale_rows_f32,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(256),
        0,
        static_cast<hipStream_t>(stream_ptr),
        src, row_scales, dst, rows, cols
    );
    return static_cast<int>(hipGetLastError());
}

int tc_rms_norm_backward_f32(
    const float* d_y,
    const float* x,
    const float* w,
    float* dst_dx,
    int rows,
    int d,
    float eps,
    int add_to_dst,
    void* stream_ptr
) {
    if (rows == 0) return 0;
    if (rows < 0 || d <= 0) return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        k_rms_norm_backward_f32,
        dim3(static_cast<unsigned int>(rows)),
        dim3(256),
        0,
        static_cast<hipStream_t>(stream_ptr),
        d_y, x, w, dst_dx, d, eps, add_to_dst
    );
    return static_cast<int>(hipGetLastError());
}

int tc_sample_top_p_rows_f32(
    const float* logits,
    const float* temps,
    const float* top_ps,
    const uint64_t* seeds,
    uint32_t* out_ids,
    int rows,
    int vocab,
    void* stream_ptr
) {
    if (rows == 0) return 0;
    if (rows < 0 || vocab <= 0) return static_cast<int>(hipErrorInvalidValue);
    hipLaunchKernelGGL(
        k_sample_top_p_rows_f32,
        dim3(static_cast<unsigned int>(rows)),
        dim3(256),
        0,
        static_cast<hipStream_t>(stream_ptr),
        logits, temps, top_ps, seeds, out_ids, rows, vocab
    );
    return static_cast<int>(hipGetLastError());
}

} // extern "C"

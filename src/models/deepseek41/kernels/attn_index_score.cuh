// src/models/deepseek41/kernels/attn_index_score.cuh - the indexer scoring kernels of attn_index.cu: the query
// rotation, the score kernels (generic, tensor-core and two-level) and the block maxima.
// Structure and numerics follow build_attention41 of the llama.cpp DeepSeek-V4.1 support (src/models/deepseek41.cpp).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "attn_index_common.cuh"

#include "basalt/models/deepseek41/attn_index.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace basalt::models::deepseek41 {
namespace {

// ---- indexer --------------------------------------------------------------------------------------------------

// Rotates the last kRopeDim dims of every query head, then (`round`) rounds the head as an index key, in place.
// Block (token, head), a thread per dim.
__global__ void idx_rope_round_kernel(float* __restrict__ iq, const int32_t* __restrict__ pos, const float* __restrict__ freq,
                                      bool round) {
    const int t = blockIdx.x, c = threadIdx.x;
    float* v = iq + ((size_t) t * kIdxHeads + blockIdx.y) * kIdxDim;
    float o = v[c];
    const float other = __shfl_xor_sync(0xffffffffu, o, 1);
    if (c >= kIdxDim - kRopeDim) {
        float x0 = (c & 1) ? other : o, x1 = (c & 1) ? o : other;
        rotate_pair(x0, x1, (float) pos[t], freq[(c - (kIdxDim - kRopeDim)) >> 1]);
        o = (c & 1) ? x1 : x0;
    }
    v[c] = round ? rows::round_fp4p(o) : o;
}

// Rows any token of the call can see: positions ascend, so the last token sees the most. `cap` bounds the buffers.
__device__ __forceinline__ int eff_rows(const int32_t* pos, int n_tokens, int ratio, int cap) {
    return min(cap, (pos[n_tokens - 1] + 1) / ratio);
}

// score[t][j] over j < n_comp for CacheFormat::Fp16 (only rows visible to a token of the call are written);
// -inf where the row is not visible to the token or its block is not a candidate.
__global__ void idx_score_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                                 const int32_t* __restrict__ pos, const uint8_t* __restrict__ ik, int n_comp,
                                 int ratio, int block_size, const uint8_t* __restrict__ blk_ok, int blk_ld,
                                 float w_scale, float* __restrict__ scores) {
    __shared__ __align__(16) float q[kIdxHeads * kIdxDim];
    __shared__ float w[kIdxHeads];
    const int t = blockIdx.y;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    if (blockIdx.x * blockDim.x >= n_eff) return;
    for (int i = threadIdx.x; i < kIdxHeads * kIdxDim; i += blockDim.x) q[i] = iq[(size_t) t * kIdxHeads * kIdxDim + i];
    if (threadIdx.x < kIdxHeads) w[threadIdx.x] = iw[t * kIdxHeads + threadIdx.x];
    __syncthreads();
    // the grid is capped, so a block walks the row groups gridDim.x apart
    for (int base = blockIdx.x * blockDim.x; base < n_eff; base += gridDim.x * blockDim.x) {
        const int j = base + threadIdx.x;
        if (j >= n_eff) continue;
        const int nv = (pos[t] + 1) / ratio;
        float* out = scores + (size_t) t * n_comp + j;
        if (j >= nv || (blk_ok && !blk_ok[(size_t) t * blk_ld + j / block_size])) {
            *out = -INFINITY;
            continue;
        }
        float acc[kIdxHeads];
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) acc[h] = 0.f;
        const uint8_t* row = ik + (size_t) j * (kIdxDim * 2);
        for (int c = 0; c < kIdxDim / 8; ++c) {
            float k[8];
            const uint4 u = reinterpret_cast<const uint4*>(row)[c];
            const __half2* hp = reinterpret_cast<const __half2*>(&u);
    #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(hp[i]);
                k[2 * i] = f.x;
                k[2 * i + 1] = f.y;
            }
    #pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 a = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8]);
                const float4 b = *reinterpret_cast<const float4*>(&q[h * kIdxDim + c * 8 + 4]);
                acc[h] += k[0] * a.x + k[1] * a.y + k[2] * a.z + k[3] * a.w + k[4] * b.x + k[5] * b.y + k[6] * b.z +
                          k[7] * b.w;
            }
        }
        float s = 0.f;
    #pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) s += fmaxf(acc[h], 0.f) * (w[h] * w_scale);
        *out = s;
    }
}

// Tensor-core indexer scoring for CacheFormat::Fp8: the queries (rounded to FP4 with power-of-two scales) and the FP4
// key rows are exact in bf16, so every product is exact and only the order of the sums of the 128 dims differs.
// A block scores kTok tokens (32 heads each) against key tiles of kTcRows rows via ldmatrix +
// mma.m16n8k16.f32.bf16.bf16.f32 with XOR-swizzled smem and in-register ReLU*w head reduction.
constexpr int kTcTok = 8, kTcRows = 64, kTcScoreBlocks = 128;
static_assert(kIdxRowBytes == 80, "index key row is 80 B");

template <int kTok>
constexpr size_t tc_smem_bytes() {
    return (size_t) kTok * kIdxHeads * kIdxDim * 2 + (size_t) kTcRows * kIdxDim * 2 + (size_t) kTok * kTcRows * 4;
}

__device__ __forceinline__ int swiz_idx128(int row, int col8) {
    return row * kIdxDim + ((col8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ void ldsm4_u16(uint32_t d[4], const void* p) {
    // `volatile` + `"memory"` (the [pb7c-ldm] rule): the fragment load must not be hoisted across the
    // cp/wait/syncthreads staging edge in a fresh instruction schedule.
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void mma16816_bf16(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint4 f8_to_bf16x8(const float k[8]) {
    uint4 u;
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(k[0], k[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(k[2], k[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(k[4], k[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(k[6], k[7]);
    u.x = *reinterpret_cast<const uint32_t*>(&b0);
    u.y = *reinterpret_cast<const uint32_t*>(&b1);
    u.z = *reinterpret_cast<const uint32_t*>(&b2);
    u.w = *reinterpret_cast<const uint32_t*>(&b3);
    return u;
}

// Eight FP4p key values (eight E2M1 codes and their UE8M0 power-of-two scale byte) as four bf16x2 words, exact.
// The `45ba18397` construction: rows::fp4p_values<8> (E2M1 -> FP32 with the UE8M0 scale folded in, times 2^14)
// then f8_to_bf16x8; both operands carry the same power-of-two shift, so the products are exact in BF16.
__device__ __forceinline__ uint4 fp4p8_to_bf16x8(uint32_t codes, uint32_t scale_byte) {
    float k[8];
    rows::fp4p_values<8>(codes, scale_byte, k);
    return f8_to_bf16x8(k);
}

template <int kTok>
__global__ void __launch_bounds__(kTok * 64, kTok == 2 ? 3 : kTok == 4 ? 2 : 1)
idx_score_tc_kernel(const float* __restrict__ iq, const float* __restrict__ iw,
                    const int32_t* __restrict__ pos, int n_tokens,
                    const uint8_t* __restrict__ ik, int n_comp, int ratio,
                    float w_scale, float* __restrict__ scores) {
    constexpr int kThreads = kTok * 64;
    constexpr int kM = kTok * kIdxHeads;
    extern __shared__ __align__(128) unsigned char tc_smem[];
    uint16_t* As = reinterpret_cast<uint16_t*>(tc_smem);
    uint16_t* Bs = As + (size_t) kM * kIdxDim;
    float* part = reinterpret_cast<float*>(Bs + (size_t) kTcRows * kIdxDim);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r8 = lane & 7;
    const int id = lane >> 3;
    const int tok = warp >> 1;
    const int half = warp & 1;

    const int t0 = blockIdx.y * kTok;
    const int nt = min(kTok, n_tokens - t0);
    const int n_eff = eff_rows(pos, n_tokens, ratio, n_comp);
    if (blockIdx.x * kTcRows >= n_eff) return;

    // Load queries [kM][128] into XOR-swizzled BF16 smem (8 floats -> 1 uint4 per iter).
    for (int i = tid; i < kM * (kIdxDim / 8); i += kThreads) {
        const int r = i >> 4, col8 = i & 15, t = r >> 5;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (t < nt) {
            const float* qp = iq + ((size_t) (t0 + t) * kIdxHeads + (r & 31)) * kIdxDim + (col8 << 3);
            const float4 f0 = *reinterpret_cast<const float4*>(qp);
            const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
            const float kv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            v = f8_to_bf16x8(kv);
        }
        *reinterpret_cast<uint4*>(As + swiz_idx128(r, col8)) = v;
    }
    const float w0 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + (lane >> 2)] * w_scale) : 0.f;
    const float w1 = tok < nt ? (iw[(t0 + tok) * kIdxHeads + half * 16 + (lane >> 2) + 8] * w_scale) : 0.f;
    const int nv_tok = (tok < nt) ? ((pos[t0 + tok] + 1) / ratio) : 0;
    __syncthreads();

    for (int base = blockIdx.x * kTcRows; base < n_eff; base += gridDim.x * kTcRows) {
        // Decode kTcRows FP4p key rows into XOR-swizzled BF16 Bs.
        for (int i = tid; i < kTcRows * (kIdxDim / 8); i += kThreads) {
            const int r = i >> 4, col8 = i & 15, j = base + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (j < n_eff) {
                const uint8_t* row = ik + (size_t) j * kIdxRowBytes;
                const uint32_t sw = *reinterpret_cast<const uint32_t*>(row + kIdxDim / 2);
                v = fp4p8_to_bf16x8(reinterpret_cast<const uint32_t*>(row)[col8], (sw >> (8 * (col8 >> 2))) & 0xffu);
            }
            *reinterpret_cast<uint4*>(Bs + swiz_idx128(r, col8)) = v;
        }
        __syncthreads();

        float s_even[8], s_odd[8];
        if (tok < nt) {
            float acc[8][4];
#pragma unroll
            for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

            const int m_base = warp * 16;
#pragma unroll
            for (int k0 = 0; k0 < kIdxDim; k0 += 16) {
                uint32_t a[4];
                ldsm4_u16(a, As + swiz_idx128(m_base + (id & 1) * 8 + r8, (k0 >> 3) + (id >> 1)));
#pragma unroll
                for (int nb = 0; nb < 4; ++nb) {
                    uint32_t b[4];
                    ldsm4_u16(b, Bs + swiz_idx128(nb * 16 + (id >> 1) * 8 + r8, (k0 >> 3) + (id & 1)));
                    mma16816_bf16(acc[2 * nb], a, b[0], b[1]);
                    mma16816_bf16(acc[2 * nb + 1], a, b[2], b[3]);
                }
            }

            // In-register ReLU * w_scaled reduction across the 16 heads owned by this warp.
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                float se = fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1;
                float so = fmaxf(acc[n][1], 0.f) * w0 + fmaxf(acc[n][3], 0.f) * w1;
                se += __shfl_xor_sync(0xffffffffu, se, 16);
                so += __shfl_xor_sync(0xffffffffu, so, 16);
                se += __shfl_xor_sync(0xffffffffu, se, 8);
                so += __shfl_xor_sync(0xffffffffu, so, 8);
                se += __shfl_xor_sync(0xffffffffu, se, 4);
                so += __shfl_xor_sync(0xffffffffu, so, 4);
                s_even[n] = se;
                s_odd[n] = so;
            }
            if (half == 0 && lane < 4) {
#pragma unroll
                for (int n = 0; n < 8; ++n) {
                    part[tok * kTcRows + n * 8 + lane * 2] = s_even[n];
                    part[tok * kTcRows + n * 8 + lane * 2 + 1] = s_odd[n];
                }
            }
        }
        __syncthreads();
        if (half == 1 && tok < nt && lane < 4) {
            float* out_row = scores + (size_t) (t0 + tok) * n_comp;
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                const int jj0 = n * 8 + lane * 2;
                const int j0 = base + jj0;
                if (j0 < n_eff) out_row[j0] = j0 < nv_tok ? (part[tok * kTcRows + jj0] + s_even[n]) : -INFINITY;
                const int j1 = j0 + 1;
                if (j1 < n_eff) out_row[j1] = j1 < nv_tok ? (part[tok * kTcRows + jj0 + 1] + s_odd[n]) : -INFINITY;
            }
        }
    }
}

// Level-2 (or single-token full when cand_ids == nullptr) tensor-core scorer: scores token blockIdx.y's visible or
// candidate rows into scores[t * n_comp + 0..n_cand), bitwise identical to idx_score_tc_kernel.
constexpr int kL2Threads = 128;  // 4 warps: 2 head-halves x 2 N-halves of 32 keys
constexpr int kL2Blocks = 64;
constexpr size_t kL2Smem = (size_t) kIdxHeads * kIdxDim * 2 + (size_t) kTcRows * kIdxDim * 2 + (size_t) kTcRows * 4;

__global__ void __launch_bounds__(kL2Threads, 4) idx_score_l2_tc_kernel(
    const float* __restrict__ iq, const float* __restrict__ iw, const int32_t* __restrict__ pos,
    const uint8_t* __restrict__ ik, int n_comp, int ratio, int block_size,
    const int32_t* __restrict__ cand_ids, const int32_t* __restrict__ cand_n, float w_scale,
    float* __restrict__ scores) {
    extern __shared__ __align__(128) unsigned char l2_smem[];
    uint16_t* As = reinterpret_cast<uint16_t*>(l2_smem);
    uint16_t* Bs = As + (size_t) kIdxHeads * kIdxDim;
    float* part = reinterpret_cast<float*>(Bs + (size_t) kTcRows * kIdxDim);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r8 = lane & 7;
    const int id = lane >> 3;
    const int half = warp & 1;
    const int n_half = warp >> 1;  // 0: keys 0..31, 1: keys 32..63
    const int t = blockIdx.y;

    const int nv = min(n_comp, (pos[t] + 1) / ratio);
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int cn = cand_ids ? cand_n[t] : n_blk;
    const bool all_blks = !cand_ids || cn >= n_blk;
    const int n_cand = all_blks ? nv : (cn * block_size);
    if (blockIdx.x * kTcRows >= n_cand) return;

    const int32_t* cids = cand_ids ? cand_ids + (size_t) t * kMaxCandBlocks : nullptr;
    for (int i = tid; i < kIdxHeads * (kIdxDim / 8); i += kL2Threads) {
        const int r = i >> 4, col8 = i & 15;
        const float* qp = iq + ((size_t) t * kIdxHeads + r) * kIdxDim + (col8 << 3);
        const float4 f0 = *reinterpret_cast<const float4*>(qp);
        const float4 f1 = *reinterpret_cast<const float4*>(qp + 4);
        const float kv[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        *reinterpret_cast<uint4*>(As + swiz_idx128(r, col8)) = f8_to_bf16x8(kv);
    }
    const float w0 = iw[t * kIdxHeads + half * 16 + (lane >> 2)] * w_scale;
    const float w1 = iw[t * kIdxHeads + half * 16 + (lane >> 2) + 8] * w_scale;
    __syncthreads();

    float* out_row = scores + (size_t) t * n_comp;

    for (int base = blockIdx.x * kTcRows; base < n_cand; base += gridDim.x * kTcRows) {
        for (int i = tid; i < kTcRows * (kIdxDim / 8); i += kL2Threads) {
            const int r = i >> 4, col8 = i & 15, ci = base + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (ci < n_cand) {
                const int j = all_blks ? ci : (cids[ci / block_size] * block_size + (ci % block_size));
                if (j >= 0 && j < nv) {
                    const uint8_t* row = ik + (size_t) j * kIdxRowBytes;
                    const uint32_t sw = *reinterpret_cast<const uint32_t*>(row + kIdxDim / 2);
                    v = fp4p8_to_bf16x8(reinterpret_cast<const uint32_t*>(row)[col8], (sw >> (8 * (col8 >> 2))) & 0xffu);
                }
            }
            *reinterpret_cast<uint4*>(Bs + swiz_idx128(r, col8)) = v;
        }
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;

        const int m_base = half * 16;
        const int n_base = n_half * 32;
#pragma unroll
        for (int k0 = 0; k0 < kIdxDim; k0 += 16) {
            uint32_t a[4];
            ldsm4_u16(a, As + swiz_idx128(m_base + (id & 1) * 8 + r8, (k0 >> 3) + (id >> 1)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb) {
                uint32_t b[4];
                ldsm4_u16(b, Bs + swiz_idx128(n_base + nb * 16 + (id >> 1) * 8 + r8, (k0 >> 3) + (id & 1)));
                mma16816_bf16(acc[2 * nb], a, b[0], b[1]);
                mma16816_bf16(acc[2 * nb + 1], a, b[2], b[3]);
            }
        }

        float s_even[4], s_odd[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            float se = fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1;
            float so = fmaxf(acc[n][1], 0.f) * w0 + fmaxf(acc[n][3], 0.f) * w1;
            se += __shfl_xor_sync(0xffffffffu, se, 16);
            so += __shfl_xor_sync(0xffffffffu, so, 16);
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            so += __shfl_xor_sync(0xffffffffu, so, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            so += __shfl_xor_sync(0xffffffffu, so, 4);
            s_even[n] = se;
            s_odd[n] = so;
        }
        if (half == 0 && lane < 4) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                part[n_base + n * 8 + lane * 2] = s_even[n];
                part[n_base + n * 8 + lane * 2 + 1] = s_odd[n];
            }
        }
        __syncthreads();
        if (half == 1 && lane < 4) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int jj0 = n_base + n * 8 + lane * 2;
                const int ci0 = base + jj0;
                if (ci0 < n_cand) {
                    const int j0 = all_blks ? ci0 : (cids[ci0 / block_size] * block_size + (ci0 % block_size));
                    out_row[ci0] = (j0 >= 0 && j0 < nv) ? (part[jj0] + s_even[n]) : -INFINITY;
                }
                const int ci1 = ci0 + 1;
                if (ci1 < n_cand) {
                    const int j1 = all_blks ? ci1 : (cids[ci1 / block_size] * block_size + (ci1 % block_size));
                    out_row[ci1] = (j1 >= 0 && j1 < nv) ? (part[jj0 + 1] + s_odd[n]) : -INFINITY;
                }
            }
        }
    }
}

// Best score per block, plus 1e30 on the block holding the newest visible row.
__global__ void block_max_kernel(const float* __restrict__ scores, const int32_t* __restrict__ pos, int n_comp,
                                 int ratio, int block_size, float* __restrict__ bscore) {
    const int t = blockIdx.y;
    const int n_blk = (n_comp + block_size - 1) / block_size;
    const int n_eff = eff_rows(pos, gridDim.y, ratio, n_comp);
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= (n_eff + block_size - 1) / block_size) return;
    float m = -INFINITY;
    for (int j = b * block_size; j < min(n_eff, (b + 1) * block_size); ++j) m = fmaxf(m, scores[(size_t) t * n_comp + j]);
    const int nv = (pos[t] + 1) / ratio;
    if (nv > 0 && (nv - 1) / block_size == b) m += 1e30f;
    bscore[(size_t) t * n_blk + b] = m;
}

__global__ void mark_blocks_kernel(const int32_t* __restrict__ cand, const int32_t* __restrict__ cand_n, int n_blk,
                                   const int32_t* __restrict__ pos, int n_comp, int ratio, int block_size,
                                   uint8_t* __restrict__ ok) {
    const int t = blockIdx.x;
    const int n_eff = (eff_rows(pos, gridDim.x, ratio, n_comp) + block_size - 1) / block_size;
    for (int i = threadIdx.x; i < n_eff; i += blockDim.x) ok[(size_t) t * n_blk + i] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < cand_n[t]; i += blockDim.x) {
        const int b = cand[(size_t) t * kMaxCandBlocks + i];
        if (b >= 0 && b < n_eff) ok[(size_t) t * n_blk + b] = 1;
    }
}

}  // namespace
}  // namespace basalt::models::deepseek41

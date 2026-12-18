// src/kernels/cuda/dense_ops.cu - see include/basalt/kernels/dense_ops.hpp.
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "philox.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <type_traits>

#include <algorithm>
#include <cmath>

// One translation unit on purpose.  A .cu file is one CUDA module, and a module loads as a whole at the first use of
// any of its kernels (the engine loads kernels lazily).  The .cuh parts are this file's sections by role, included
// where the section stands; a part built as a .cu of its own would load at its own first use, which can fall inside
// a decode window.

constexpr int FD_T = 32, FD_N = 64, FD_K = 16;
__global__ void __launch_bounds__(128) f32_rows_dot_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                           float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[FD_K][FD_T + 4];
    __shared__ __align__(16) float ws[FD_K][FD_N + 4];
    const int tid = threadIdx.x, tr = tid / (FD_N / 4), tc = tid % (FD_N / 4);
    const int64_t t0 = (int64_t) blockIdx.x * FD_T, n0 = (int64_t) blockIdx.y * FD_N;
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < K; k0 += FD_K) {
        {
            const int r = tid / 4, kq = (tid % 4) * 4;
            const float4 v = *reinterpret_cast<const float4*>(x + min(t0 + r, T - 1) * K + k0 + kq);
            xs[kq][r] = v.x;
            xs[kq + 1][r] = v.y;
            xs[kq + 2][r] = v.z;
            xs[kq + 3][r] = v.w;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = r + h * FD_T;
                const float4 u = *reinterpret_cast<const float4*>(w + min(n0 + n, N - 1) * K + k0 + kq);
                ws[kq][n] = u.x;
                ws[kq + 1][n] = u.y;
                ws[kq + 2][n] = u.z;
                ws[kq + 3][n] = u.w;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < FD_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][tr * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tc * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t t = t0 + tr * 4 + i, n = n0 + tc * 4 + j;
            if (t < T && n < N) y[t * N + n] = acc[i][j];
        }
}

// The GDN a/b projections of a prompt chunk with the gates fused: a and b are the first and last HV (= 48) rows of w
// [2 HV][K] (BF16), gate[t][h] = softplus(a + dt[h]) * ssm_a[h], beta[t][h] = sigmoid(b) - the expressions of gdn_gates.
// The product runs on BF16 tensor cores (m16n8k16): x is split into two BF16 terms (hi + lo, about 17 bits of x; the BF16
// weights are exact), fp32 accumulation.  A 2,048-row chunk is only 128 token tiles of 16, so K is split over a cluster
// of GP_S blocks (each a 64-token tile over all 96 rows and a K / GP_S slice); the partial sums meet through distributed
// shared memory, summed in rank order (deterministic), and each block applies the gates to its 8 tokens.  The four warps
// of a block read the same weights, so those come from L1.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES - its
// bf16_gdn_gating_proj_gemm_mma fuses the same gating into the a/b projection's epilogue over a split K.
constexpr int GP_AHEAD = 1;   // K / GP_S must be a multiple of 32 GP_AHEAD
constexpr int GP_S = 8, GP_TT = 64;
// In: FP32 x (two BF16 terms) or BF16 x (exact: one term); GP_HV the value heads (48 or 32)
template <class In, int GP_HV>
__global__ void __launch_bounds__(128)
    gdn_gating_proj_kernel(const In* __restrict__ x, const uint16_t* __restrict__ w, const float* __restrict__ dt,
                           const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int64_t T,
                           int64_t K, float* __restrict__ scratch, unsigned* __restrict__ epoch) {
    // Adamant: the cluster split-K (map_shared_rank) is sm_90+; the parts ride global scratch with a per-tile
    // arrival counter (the hc8_gr cta_signal pattern), so a plain grid covers sm_86/sm_89
    constexpr int GP_LD = 2 * GP_HV + 8, GP_NF = 2 * GP_HV / 8;
    __shared__ __align__(16) float part[GP_TT * GP_LD];   // the two float2 writes hit rows warp*16+g and
                                                           // warp*16+g+8 (g = lane >> 2 in 0..7): max row 63
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int rank = blockIdx.z;
    const int64_t tile0 = (int64_t) blockIdx.x * GP_TT, t0 = tile0 + warp * 16;
    const int64_t kslice = K / GP_S, kbeg = rank * kslice;
    const int64_t ta = min(t0 + g, T - 1), tb = min(t0 + g + 8, T - 1);
    // thread c reads 8 consecutive k per 32 (an mma step takes them as the pairs 0,1 and 2,3: the k order inside a step is
    // free), so the four lanes of a row read 128 contiguous bytes of x and 64 of w, one wide load each
    const In* xa = x + ta * K + kbeg + 8 * c;
    const In* xb = x + tb * K + kbeg + 8 * c;
    const uint16_t* wp = w + (int64_t) g * K + kbeg + 8 * c;   // row 8 j + g of the 96
    float acc[GP_NF][4] = {};
    float4 qx[GP_AHEAD][4];   // the loads run GP_AHEAD steps of 32 k ahead of the products (a register queue)
    uint4 qw[GP_AHEAD][GP_NF];
    auto fetch = [&](int d, int64_t k) {
        if constexpr (sizeof(In) == 4) {
            qx[d][0] = *reinterpret_cast<const float4*>(xa + k);
            qx[d][1] = *reinterpret_cast<const float4*>(xa + k + 4);
            qx[d][2] = *reinterpret_cast<const float4*>(xb + k);
            qx[d][3] = *reinterpret_cast<const float4*>(xb + k + 4);
        } else {   // the eight BF16 values as raw bits in the first two queue slots
            const uint4 ua = *reinterpret_cast<const uint4*>(xa + k), ub = *reinterpret_cast<const uint4*>(xb + k);
            qx[d][0] = *reinterpret_cast<const float4*>(&ua);
            qx[d][2] = *reinterpret_cast<const float4*>(&ub);
        }
#pragma unroll
        for (int j = 0; j < GP_NF; ++j) qw[d][j] = *reinterpret_cast<const uint4*>(wp + (int64_t) 8 * j * K + k);
    };
    auto bf2 = [](float lo, float hi) { return __floats2bfloat162_rn(lo, hi); };
    auto bits = [](__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); };
#pragma unroll
    for (int d = 0; d < GP_AHEAD; ++d) fetch(d, 32 * d);
    for (int64_t k = 0; k < kslice; k += 32 * GP_AHEAD) {
#pragma unroll
        for (int d = 0; d < GP_AHEAD; ++d) {
            float4 fx[4];
            uint4 wv[GP_NF];
#pragma unroll
            for (int i = 0; i < 4; ++i) fx[i] = qx[d][i];
#pragma unroll
            for (int j = 0; j < GP_NF; ++j) wv[j] = qw[d][j];
            if (k + 32 * (GP_AHEAD + d) < kslice) fetch(d, k + 32 * (GP_AHEAD + d));
#pragma unroll
            for (int step = 0; step < 2; ++step) {   // x = hi + lo, both BF16 (about 17 bits of x), one m16n8k16 each
                if constexpr (sizeof(In) == 2) {   // BF16 x: the codes themselves, one term
                    const uint4 ua = *reinterpret_cast<const uint4*>(&fx[0]), ub = *reinterpret_cast<const uint4*>(&fx[2]);
                    const unsigned h0 = step ? ua.z : ua.x, h1 = step ? ub.z : ub.x, h2 = step ? ua.w : ua.y, h3 = step ? ub.w : ub.y;
#pragma unroll
                    for (int j = 0; j < GP_NF; ++j) {
                        const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                     : "r"(h0), "r"(h1), "r"(h2), "r"(h3), "r"(b0), "r"(b1));
                    }
                    continue;
                }
                const float4 xa4 = fx[step], xb4 = fx[2 + step];
                const __nv_bfloat162 ha0 = bf2(xa4.x, xa4.y), ha1 = bf2(xa4.z, xa4.w);
                const __nv_bfloat162 hb0 = bf2(xb4.x, xb4.y), hb1 = bf2(xb4.z, xb4.w);
                const unsigned hi0 = bits(ha0), hi1 = bits(hb0), hi2 = bits(ha1), hi3 = bits(hb1);
                const unsigned lo0 = bits(bf2(xa4.x - __low2float(ha0), xa4.y - __high2float(ha0)));
                const unsigned lo1 = bits(bf2(xb4.x - __low2float(hb0), xb4.y - __high2float(hb0)));
                const unsigned lo2 = bits(bf2(xa4.z - __low2float(ha1), xa4.w - __high2float(ha1)));
                const unsigned lo3 = bits(bf2(xb4.z - __low2float(hb1), xb4.w - __high2float(hb1)));
#pragma unroll
                for (int j = 0; j < GP_NF; ++j) {
                    const unsigned b0 = step ? wv[j].z : wv[j].x, b1 = step ? wv[j].w : wv[j].y;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(lo0), "r"(lo1), "r"(lo2), "r"(lo3), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(acc[j][0]), "+f"(acc[j][1]), "+f"(acc[j][2]), "+f"(acc[j][3])
                                 : "r"(hi0), "r"(hi1), "r"(hi2), "r"(hi3), "r"(b0), "r"(b1));
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < GP_NF; ++j) {
        *reinterpret_cast<float2*>(part + (warp * 16 + g) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][0], acc[j][1]);
        *reinterpret_cast<float2*>(part + (warp * 16 + g + 8) * GP_LD + 8 * j + 2 * c) = make_float2(acc[j][2], acc[j][3]);
    }
    // R1 FIX: the distributed-smem cluster (map_shared_rank) is sm_90+; the first de-cluster
    // attempt published per-rank tiles and SPUN on an arrival counter -- but a plain grid
    // gives NO co-residency guarantee for the GP_S ranks of one tile (clusters did), so the
    // spin deadlocked under load: 'verify: layer 0 never rang' on the step-9 serve (the same
    // suspect as #50/#85/#132). The reduction now uses per-element atomicAdd into a
    // zeroed accumulator -- no inter-CTA wait at all: every rank adds its partial
    // independently (commutative sum of all GP_S partials per element), and the LAST rank to
    // arrive (monotonic epoch, zeroed per launch) reduces the tiles into gate/beta and
    // self-resets the accumulator for the next launch.
    const int64_t base = (int64_t) blockIdx.x * GP_TT * GP_LD;
    for (int idx = tid; idx < GP_TT * GP_LD; idx += 128) {
        const int r = idx / GP_LD, j = idx % GP_LD;
        atomicAdd(&scratch[base + idx], part[r * GP_LD + j]);
    }
    __threadfence();
    __shared__ unsigned done;
    if (tid == 0) done = atomicAdd(&epoch[blockIdx.x], 1u) + 1u;   // arrival AFTER the adds
    __syncthreads();
    if (done != (unsigned) GP_S) return;
    for (int idx = tid; idx < GP_TT * GP_HV; idx += 128) {
        const int tl = idx / GP_HV, h = idx % GP_HV;
        const int64_t t = tile0 + tl;
        if (t >= T) continue;
        const float a = scratch[base + (int64_t) tl * GP_LD + h];
        const float b = scratch[base + (int64_t) tl * GP_LD + GP_HV + h];
        const float v = a + dt[h];
        gate[t * GP_HV + h] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
        beta[t * GP_HV + h] = 1.0f / (1.0f + __expf(-b));
    }
    // self-reset the accumulator AFTER the reduce loop's reads (one CTA per tile owns them)
    for (int idx = tid; idx < GP_TT * GP_LD; idx += 128) scratch[base + idx] = 0.f;
}

// Block (row t, head j): j < n_head a query head, else a key/value head; one thread per head dim.
__device__ __forceinline__ float ldf(const float* p) { return *p; }
__device__ __forceinline__ float ldf(const __nv_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
// no segment table: the call's rows are one window's
struct NoPrepSegs {};
// device-resident segment table: shared metadata plus this layer's KV pointers at stride `kv_stride`
struct DevPrepSegs {
    const AttnBatchMeta* meta = nullptr;
    const AttnSegKv* kv = nullptr;
    int kv_stride = 1;
};
template <int HDW, class In = float, class QO = float, class Segs = NoPrepSegs>
// (launched through launch_pdl: the earlier kernels' outputs are read after pdl_wait, so they are not __restrict__)
__global__ void __launch_bounds__(HDW) attn_qk_prepare_kernel(const In* q_full, const In* k, const In* v,
                                                            const float* __restrict__ q_norm,
                                                            const float* __restrict__ k_norm, float eps, RopeSpec rope,
                                                            const int32_t* pos, int n_head, int n_kv, QO* q_out,
                                                            __half* k_cache, __half* v_cache, int64_t cell0, int q_stride,
                                                            int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv,
                                                            Segs segs) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[HDW / 32];
    __shared__ float xs[HDW], ks8[HDW], vs8[HDW];
    int64_t t = blockIdx.x;
    // a batch window's row t: its inputs and outputs at row t, its cells those of its segment's session from the segment's
    // first position (the same arithmetic as the segment's own launch)
    int64_t seg_t = t;
    int64_t seg_cell0 = cell0;
    if constexpr (!std::is_same_v<Segs, NoPrepSegs>) {
        int sk = 0;
        if constexpr (std::is_same_v<Segs, DevPrepSegs>) {
            const AttnBatchMeta& m = *segs.meta;
            while (sk + 1 < m.n && t >= m.row0[sk + 1]) ++sk;
            seg_t = t - m.row0[sk];
            const AttnSegKv& kv = segs.kv[(size_t) sk * (size_t) segs.kv_stride];
            k_cache = (__half*) kv.kc;
            v_cache = (__half*) kv.vc;
            cell0_dev = m.pos0 + sk;
            q8 = kv.q8;
            far_kv = kv.far_kv;
        } else {
            while (sk + 1 < segs.n && t >= segs.row0[sk + 1]) ++sk;
            seg_t = t - segs.row0[sk];
            k_cache = (__half*) segs.kc[sk];
            v_cache = (__half*) segs.vc[sk];
            cell0_dev = segs.cell0[sk];
            seg_cell0 = segs.cell_host[sk];
            q8 = segs.q8[sk];
            far_kv = segs.far_kv[sk];
        }
    }
    const int j = blockIdx.y, d = threadIdx.x;
    const bool is_q = j < n_head;
    const int head = is_q ? j : j - n_head;
    const float x = is_q ? ldf(q_full + (t * n_head + head) * q_stride + d) : ldf(k + (t * n_kv + head) * HDW + d);
    const float inv = rsqrtf(block_sum(x * x, red) / (float) HDW + eps);
    float y = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    const int half = rope.rot / 2;
    xs[d] = y;
    __syncthreads();
    if (d < rope.rot) {
        const int i = d < half ? d : d - half;
        const float inv_freq = rope.inv_freq[i];
        const float ang = (float) pos[t * 3 + rope.axis[i]] * inv_freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        if (rope.mscale != 1.0f) {
            sn *= rope.mscale;
            cs *= rope.mscale;
        }
        y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    }
    // an NVFP4 cache holds the keys turned by the Hadamard transform, so the queries read against it are turned too (the
    // transform is orthonormal: every dot product is the same); K8V5 turns K, V and every query alike. The whole block
    // takes this branch or none of it.
    if constexpr (HDW == 256) {
        if (q8.fp4 || q8.k8v5) y = kv4_hadamard256(y, xs, d);
    }
    if (is_q) {
        stf(q_out + (t * n_head + head) * HDW + d, y);
        return;
    }
    const int64_t c0 = cell0_dev ? (int64_t) *cell0_dev : seg_cell0;
    int64_t cell = cap > 0 ? (c0 + seg_t) % cap : c0 + seg_t;
    const bool fa = cell >= far_kv.at;   // a split cache's far cell: its row in the far buffers
    if (fa) cell -= far_kv.at;
    const float vv = ldf(v + (t * n_kv + head) * HDW + d);
    if (!q8.k) {
        kv_head(fa ? (__half*) far_kv.k : k_cache, fa ? 0 : q8.cs, cell, n_kv, head, HDW)[d] = __float2half_rn(y);
        kv_head(fa ? (__half*) far_kv.v : v_cache, fa ? 0 : q8.cs, cell, n_kv, head, HDW)[d] = __float2half_rn(vv);
        return;
    }
    if (fa) q8 = far_kv.q8;
    if (q8.k8v5) {
        // K8V5: K's Q8_0 block and V's Q5_1 block of this 32-value group; the warp is the group (d / 32), the lane the
        // element. V was turned by the same transform as K and the query above, so the output is rotated back later.
        const float vr = kv4_hadamard256(vv, xs, d);
        const int b = d >> 5, lane = d & 31;
        uint16_t kd;
        const int8_t kq = kv8_q8_lane(y, kd);
        kv8_store_q8(kv_head(reinterpret_cast<block_q8_0_kv*>(q8.k), q8.cs, cell, n_kv, head,
                             (int64_t) (kv8_key_bytes(HDW) / sizeof(block_q8_0_kv))) + b, lane, kd, kq);
        uint16_t vd, vm;
        uint32_t qh;
        const uint8_t byte = kv8_q5_lane(vr, vd, vm, qh);
        kv8_store_q5(kv_head(reinterpret_cast<block_q5_1_kv*>(q8.v), q8.cs, cell, n_kv, head,
                             (int64_t) (kv8_value_bytes(HDW) / sizeof(block_q5_1_kv))) + b, lane, vd, vm, qh, byte);
        return;
    }
    if (q8.fp4) {
        // NVFP4: per 16 values (16 lanes of a warp) the E4M3 scale amax / 6, each value the nearest E2M1 code against the
        // decoded scale; a lane pair packs its two codes into one byte, the even dim in the low nibble
        const uint32_t sk = kv4_group_scale(kv4_amax16(y)), sv = kv4_group_scale(kv4_amax16(vv));
        const uint32_t ck = kv4_group_code(y, kv4_e4m3_value(sk)), cv = kv4_group_code(vv, kv4_e4m3_value(sv));
        const uint32_t nk = __shfl_down_sync(0xffffffffu, ck, 1), nv = __shfl_down_sync(0xffffffffu, cv, 1);
        if ((d & 1) == 0) {
            kv_head(reinterpret_cast<uint8_t*>(q8.k), q8.cs, cell, n_kv, head, HDW / 2)[d / 2] = (uint8_t) (ck | (nk << 4));
            kv_head(reinterpret_cast<uint8_t*>(q8.v), q8.cs, cell, n_kv, head, HDW / 2)[d / 2] = (uint8_t) (cv | (nv << 4));
        }
        if ((d & 15) == 0) {
            kv_head(reinterpret_cast<uint8_t*>(q8.ks), q8.cs, cell, n_kv, head, HDW / 16)[d / 16] = (uint8_t) sk;
            kv_head(reinterpret_cast<uint8_t*>(q8.vs), q8.cs, cell, n_kv, head, HDW / 16)[d / 16] = (uint8_t) sv;
        }
        return;
    }
    // int8: per 64 values, scale = amax / 127 (stored fp16), codes rounded to nearest against the stored scale; a group
    // is two warps: each warp's max by shuffles, then the pair's (a max is exact in any order)
    float ak = fabsf(y), av = fabsf(vv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    }
    if ((d & 31) == 0) {
        ks8[d >> 5] = ak;
        vs8[d >> 5] = av;
    }
    __syncthreads();
    const int w0 = (d >> 5) & ~1;
    ak = fmaxf(ks8[w0], ks8[w0 + 1]);
    av = fmaxf(vs8[w0], vs8[w0 + 1]);
    const __half hk = __float2half_rn(ak / 127.0f), hv = __float2half_rn(av / 127.0f);
    const float sk = __half2float(hk), sv = __half2float(hv);
    const float qk = sk > 0.0f ? rintf(y / sk) : 0.0f, qv = sv > 0.0f ? rintf(vv / sv) : 0.0f;
    kv_head(q8.k, q8.cs, cell, n_kv, head, HDW)[d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qk));
    kv_head(q8.v, q8.cs, cell, n_kv, head, HDW)[d] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) {
        kv_head(q8.ks, q8.cs, cell, n_kv, head, HDW / 64)[d / 64] = __half_as_ushort(hk);
        kv_head(q8.vs, q8.cs, cell, n_kv, head, HDW / 64)[d / 64] = __half_as_ushort(hv);
    }
}

// Mode 0: out = the convolution; 1: out += it (bitwise add_scaled after mode 0); 2: its bf16 rows into out16
// (bitwise window_gemm's pack after mode 0)
template <int Mode>
__global__ void dyn_conv2_kernel(const float* x, const float* dyn, int64_t ld_dyn, const float* __restrict__ base, float* out,
                                 uint16_t* out16, int64_t T, int64_t H, int group, WindowSegs segs) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H) return;
    const int64_t t = i / H, c = i % H;
    const int64_t groups = H / group;
    const float* dr = dyn + t * ld_dyn;
    float acc = (base[c] + dr[c / group]) * x[i];
    if (t > seg_first(segs, (int) t)) acc += (base[H + c] + dr[groups + c / group]) * x[i - H];
    if constexpr (Mode == 0) out[i] = acc;
    else if constexpr (Mode == 1) out[i] += acc;
    else out16[i] = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
}

// candidate k's score at position p: its log probability plus the selector's dot v (0 without a predecessor)
__device__ __forceinline__ float candidate_score(const float* row, int k, float v, int p, const float* u_scale,
                                                 const float* c_scale) {
    const int32_t cand = __float_as_int(row[2 + 2 * k]);
    const float us = u_scale ? u_scale[p] : 1.0f;
    const float cs = c_scale ? c_scale[p] : 1.0f;
    return cand >= 0 ? us * row[3 + 2 * k] + cs * v : -INFINITY;
}

// the selector's dot of candidate `cand` after `prev` at position p, on one warp: lane L adds its ranks L, L + 32, ..
// in order (ph = pred * h rounded, then one FMA), then the warp's xor tree
__device__ __forceinline__ float candidate_dot(const float* h, const uint16_t* pred, const uint16_t* succ, int rank,
                                               int32_t prev, int32_t cand, int p, int lane) {
    float v = 0.0f;
    for (int i = lane; i < rank; i += 32) {
        const float ph = __fmul_rn(__uint_as_float((uint32_t) pred[(size_t) prev * rank + i] << 16), h[(size_t) p * rank + i]);
        v = __fmaf_rn(ph, __uint_as_float((uint32_t) succ[(size_t) cand * rank + i] << 16), v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One thread's pick at position p from the scores: the best score (temperature <= 0), or a draw from
// softmax(score / temperature) on Philox's draft stream at (seed, pos0 + p).  q gets that softmax (one-hot at the best
// for an argmax pick), conf the best entry's share.  Returns the picked candidate's index, -1 when the row has none.
__device__ int candidate_pick(const float* row, const float* score, int top, int p, const CandidateDraw& draw,
                              int32_t* ids, float* conf) {
    int best = -1;
    int first_valid = -1;
    float best_s = -INFINITY;
    for (int k = 0; k < top; ++k) {
        const int32_t ck = __float_as_int(row[2 + 2 * k]);
        if (ck < 0) continue;
        if (first_valid < 0) first_valid = k;
        if (!isnan(score[k]) && (best < 0 || score[k] > best_s)) { best = k; best_s = score[k]; }
    }
    if (draw.q_ids)
        for (int k = 0; k < top; ++k) draw.q_ids[(size_t) p * top + k] = __float_as_int(row[2 + 2 * k]);
    if (first_valid < 0) {
        if (draw.q_p)
            for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = 0.0f;
        ids[p] = 0;
        conf[p] = 0.0f;
        return -1;
    }
    if (best < 0) best = first_valid;
    const bool finite_best = isfinite(best_s);
    float z = 0.0f;
    if (finite_best) {
        for (int k = 0; k < top; ++k)
            if (score[k] > -INFINITY) z += expf(score[k] - best_s);
    } else {
        z = 1.0f;
    }
    int pick = best;
    if (draw.temperature > 0.0f && finite_best) {
        const float inv_t = 1.0f / draw.temperature;
        float zt = 0.0f;
        for (int k = 0; k < top; ++k) {
            if (score[k] > -INFINITY)
                zt += (score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t);
        }
        const float u = philox_uniform(draw.seed, (uint64_t) (draw.pos0 + p), kPhiloxDraft) * zt;
        float cum = 0.0f;
        bool found = false;
        for (int k = 0; k < top; ++k) {
            const float e = score[k] > -INFINITY
                                ? ((score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t))
                                : 0.0f;
            if (draw.q_p) draw.q_p[(size_t) p * top + k] = e / zt;
            cum += e;
            if (!found && e > 0.0f && u < cum) { pick = k; found = true; }
        }
    } else if (draw.q_p) {
        for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = k == best ? 1.0f : 0.0f;
    }
    ids[p] = __float_as_int(row[2 + 2 * pick]);
    conf[p] = z > 0.0f ? 1.0f / z : 0.0f;
    return pick;
}

// One block of `rank` threads walks the positions: each warp scores its candidates after the pick before (a warp sum
// over the rank), then one thread picks.  Two barriers a position.
__global__ void candidate_path_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int n, int32_t* __restrict__ ids,
                                      float* __restrict__ conf, CandidateDraw draw,
                                      const float* __restrict__ u_scale, const float* __restrict__ c_scale,
                                      int64_t lp_slot, int64_t h_slot, int64_t anchor_slot, int64_t out_slot) {
    __shared__ float score[64];
    __shared__ int32_t prev_s;
    const int r = threadIdx.x, lane = r & 31, warp = r >> 5, warps = blockDim.x >> 5;
    lp_rows += (size_t) blockIdx.x * lp_slot;   // a launch of several slots: this block's
    h += (size_t) blockIdx.x * h_slot;
    anchor += (size_t) blockIdx.x * anchor_slot;
    ids += (size_t) blockIdx.x * out_slot;
    conf += (size_t) blockIdx.x * out_slot;
    if (r == 0) prev_s = *anchor;
    __syncthreads();
    for (int p = 0; p < n; ++p) {
        const float* row = lp_rows + (size_t) p * stride;
        const int32_t prev = prev_s;
        for (int k = warp; k < top; k += warps) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            const float v = cand >= 0 && prev >= 0 ? candidate_dot(h, pred, succ, rank, prev, cand, p, lane) : 0.0f;
            if (lane == 0) score[k] = candidate_score(row, k, v, p, u_scale, c_scale);
        }
        __syncthreads();
        if (r == 0) {
            const int pick = candidate_pick(row, score, top, p, draw, ids, conf);
            prev_s = pick >= 0 ? __float_as_int(row[2 + 2 * pick]) : -1;
        }
        __syncthreads();
    }
}

// The walk's selector dots for every predecessor it could take, all at once: block (k', p) takes the predecessor
// row p - 1's candidate k' (the anchor at p = 0), warp k candidate k of row p; pairs[p][k'][k] (unset where either
// is missing).  The walk then only reads them.
__global__ void candidate_pairs_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                       const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                       const int32_t* __restrict__ anchor, float* __restrict__ pairs) {
    pdl_wait();
    const int kp = blockIdx.x, p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    if (p == 0 && kp > 0) return;
    const int32_t prev = p == 0 ? *anchor : __float_as_int(lp_rows[(size_t) (p - 1) * stride + 2 + 2 * kp]);
    if (prev < 0) return;
    const float* row = lp_rows + (size_t) p * stride;
    float* out = pairs + ((size_t) p * top + kp) * top;
    for (int k = warp; k < top; k += warps) {
        const int32_t cand = __float_as_int(row[2 + 2 * k]);
        if (cand < 0) continue;
        const float v = candidate_dot(h, pred, succ, rank, prev, cand, p, lane);
        if (lane == 0) out[k] = v;
    }
}

// candidate_path_kernel's walk on one warp over the pair scores: the scores of a position after its predecessor, then
// lane 0's pick
__global__ void candidate_walk_kernel(const float* __restrict__ lp_rows, int stride, int top,
                                      const int32_t* __restrict__ anchor, int n, const float* __restrict__ pairs,
                                      int32_t* __restrict__ ids, float* __restrict__ conf, CandidateDraw draw,
                                      const float* __restrict__ u_scale, const float* __restrict__ c_scale) {
    pdl_wait();
    __shared__ float score[64];
    __shared__ int32_t prev_s;
    __shared__ int prev_k;
    const int lane = threadIdx.x;
    if (lane == 0) { prev_s = *anchor; prev_k = 0; }
    __syncwarp();
    for (int p = 0; p < n; ++p) {
        const float* row = lp_rows + (size_t) p * stride;
        const float* pr = pairs + ((size_t) p * top + prev_k) * top;
        const bool has_prev = prev_s >= 0;
        for (int k = lane; k < top; k += 32) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            score[k] = candidate_score(row, k, cand >= 0 && has_prev ? pr[k] : 0.0f, p, u_scale, c_scale);
        }
        __syncwarp();
        if (lane == 0) {
            const int pick = candidate_pick(row, score, top, p, draw, ids, conf);
            prev_s = pick >= 0 ? __float_as_int(row[2 + 2 * pick]) : -1;
            prev_k = pick >= 0 ? pick : 0;
        }
        __syncwarp();
    }
}

__global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ q_full, float* __restrict__ out,
                                 int64_t n, int n_head) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t th = i / HD, d = i % HD;
    const float g = q_full[th * 2 * HD + HD + d];
    out[i] = attn[i] / (1.0f + expf(-g));
}

// attn_gate_kernel's values of one token's row (block per token) for the out projection.  E4M3: rounded with scale
// amax / 448 as prefill::fp8::quantize rounds them (bitwise).  Else rounded to BF16 (out16) with the token's largest
// |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).
template <class Q, class A = float, bool E4M3 = true>
__global__ void __launch_bounds__(256) attn_gate_token_kernel(const A* __restrict__ attn, const Q* __restrict__ q_full,
                                                              int n_head, uint8_t* __restrict__ codes, float* __restrict__ scales,
                                                              __nv_bfloat16* __restrict__ out16 = nullptr,
                                                              float* __restrict__ rowmax = nullptr) {
    constexpr int kPer = 8;   // values a thread keeps: n_head * HD <= 256 * 4 * kPer
    __shared__ float red[8];
    const int64_t t = blockIdx.x;
    const int cols = n_head * HD;
    float4 v[kPer];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = (j * 256 + (int) threadIdx.x) * 4;
        if (i >= cols) break;
        const int h = i / HD, d = i % HD;
        float4 a;
        if constexpr (sizeof(A) == 4) {
            a = *reinterpret_cast<const float4*>(attn + t * cols + i);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(attn + t * cols + i);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            a = make_float4(x0.x, x0.y, x1.x, x1.y);
        }
        float4 g;
        if constexpr (sizeof(Q) == 4) {
            g = *reinterpret_cast<const float4*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
            g = make_float4(a.x, a.y, b.x, b.y);
        }
        const float4 val = make_float4(a.x / (1.0f + expf(-g.x)), a.y / (1.0f + expf(-g.y)),
                                       a.z / (1.0f + expf(-g.z)), a.w / (1.0f + expf(-g.w)));
        if constexpr (E4M3) {
            v[j] = val;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w))));
        } else {
            const __nv_bfloat162 lo = __floats2bfloat162_rn(val.x, val.y);
            const __nv_bfloat162 hi = __floats2bfloat162_rn(val.z, val.w);
            *reinterpret_cast<uint2*>(out16 + t * cols + i) =
                make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(__low2float(lo)), fabsf(__high2float(lo))),
                               fmaxf(fabsf(__low2float(hi)), fabsf(__high2float(hi)))));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, red[i]);
    if constexpr (E4M3) {
        if (threadIdx.x == 0) scales[t] = amax / 448.0f;
        const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = (j * 256 + (int) threadIdx.x) * 4;
            if (i >= cols) break;
            const __nv_fp8x2_storage_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v[j].x * q, v[j].y * q), __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8x2_storage_t hi = __nv_cvt_float2_to_fp8x2(make_float2(v[j].z * q, v[j].w * q), __NV_SATFINITE, __NV_E4M3);
            *reinterpret_cast<uint32_t*>(codes + t * cols + i) = (uint32_t) lo | ((uint32_t) hi << 16);
        }
    } else {
        if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
    }
}


}  // namespace

namespace basalt::kernels {

void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, (cudaStream_t) stream, reinterpret_cast<__nv_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<__nv_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(reinterpret_cast<const __nv_bfloat16*>(x), y, n);
    check("to_f32");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void swiglu_bf16(const float* g, const float* u, void* h, int64_t rows, int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_bf16_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, (uint16_t*) h, rows,
               width, ld_gu);
    check("swiglu_bf16");
}

void swiglu_clamped(const float* g, const float* u, float limit, float* h, int64_t rows, int64_t width, int64_t ld_gu,
                    void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_clamped_kernel, blocks_for(rows * width), dim3(256), 0, (cudaStream_t) stream, g, u, limit, h, rows,
               width, ld_gu);
    check("swiglu_clamped");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { basalt::log::error("basalt", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (tiles && N <= 64 && K >= 1024 && K % RT_KC == 0) {   // few outputs over a long K: a warp per 8 outputs, x staged once
        bf16_rows_dot_tiles_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + 8 * RT_W - 1) / (8 * RT_W))), 32 * RT_W, 0,
                                     (cudaStream_t) stream>>>(x, w, y, T, N, K);
        check("bf16_rows_dot");
        return;
    }
    bf16_rows_dot_kernel<<<dim3((unsigned) ((T + RD_T - 1) / RD_T), (unsigned) ((N + RD_N - 1) / RD_N)), 32, 0,
                           (cudaStream_t) stream>>>(x, w, y, T, N, K);
    check("bf16_rows_dot");
}

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0) return;
    if (K % FD_K != 0) { basalt::log::error("basalt", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    if (K % 32 == 0 && (((uintptr_t) x | (uintptr_t) w) & 15) == 0) {
        if (T < 1024) {
            f32_rows_dot_cpasync_kernel<16, 32, 32, 3, 8, 8, 6>
                <<<dim3((unsigned) ((T + 15) / 16), (unsigned) ((N + 31) / 32)), 64, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else if (T < 3072) {
            f32_rows_dot_cpasync_kernel<32, 64, 32, 3, 8, 16, 3>
                <<<dim3((unsigned) ((T + 31) / 32), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        } else {
            f32_rows_dot_cpasync_kernel<48, 64, 16, 4, 8, 16, 3>
                <<<dim3((unsigned) ((T + 47) / 48), (unsigned) ((N + 63) / 64)), 128, 0, (cudaStream_t) stream>>>(x, w, y, T, N, K);
        }
    } else {
        f32_rows_dot_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T), (unsigned) ((N + FD_N - 1) / FD_N)), 128, 0,
                              (cudaStream_t) stream>>>(x, w, y, T, N, K);
    }
    check("f32_rows_dot");
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    // the per-tile part rows + a monotonic arrival counter per tile block (never reset: each launch's gridDim.x
    // entries start from the previous launch's GP_S and climb again -- the wait is `>= GP_S` on THIS launch's count,
    // so the counters must be zeroed per launch; a small device memset covers gridDim.x entries)
    const int64_t tiles = grid.x;
    // the step-9 audit (the consult's S2): the d346ee62 rewrite allocated scratch/epoch with cudaMalloc on
    // EVERY call and only freed them on the error path -- a per-call VRAM leak on the prompt path, and the
    // synchronous cudaMemset is a device-wide serialization point. The hc8_gr contract instead: a static
    // scratch grown to the largest geometry seen, freed never (the process owns it).
    static float* s_scratch[16] = {};
    static unsigned* s_epoch[16] = {};
    static int64_t s_tiles[16] = {};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;   // the hc8_alloc pattern: the scratch belongs to the call's device
    float* scratch = s_scratch[dev];
    unsigned* epoch = s_epoch[dev];
    if (scratch == nullptr || s_tiles[dev] < tiles) {
        if (scratch) { cudaFree(scratch); cudaFree(epoch); }
        scratch = nullptr; epoch = nullptr; s_tiles[dev] = 0;
        if (cudaMalloc((void**) &scratch, (size_t) tiles * GP_TT * (2 * HV + 8) * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &epoch, (size_t) tiles * sizeof(unsigned)) != cudaSuccess) {
            basalt::log::error("basalt", "gdn_gating_proj: scratch allocation failed");
            if (scratch) cudaFree(scratch);
            if (epoch) cudaFree(epoch);
            scratch = nullptr;
            std::exit(1);   // the original's contract: a failed load is fatal, like the HV/K guard above
        }
        s_scratch[dev] = scratch; s_epoch[dev] = epoch; s_tiles[dev] = tiles;
    }
    if (cudaMemsetAsync(scratch, 0, (size_t) tiles * GP_TT * (2 * HV + 8) * sizeof(float), (cudaStream_t) stream) != cudaSuccess ||
        cudaMemsetAsync(epoch, 0, (size_t) tiles * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess) {
        basalt::log::error("basalt", "gdn_gating_proj: scratch memset failed");
        std::exit(1);
    }
    if (HV == 32) gdn_gating_proj_kernel<float, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K, scratch, epoch);
    else gdn_gating_proj_kernel<float, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(x, w_ab, dt, ssm_a, gate, beta, T, K, scratch, epoch);
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if ((HV != 48 && HV != 32) || K % (32 * GP_AHEAD * GP_S) != 0) {
        basalt::log::error("basalt", "gdn_gating_proj: HV %lld K %lld", (long long) HV, (long long) K);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + GP_TT - 1) / GP_TT), 1, GP_S);
    const auto* xb = reinterpret_cast<const __nv_bfloat16*>(x);
    const int64_t tiles = grid.x;
    // the static scratch (the float overload's S2 fix): the two overloads share the layout (2*HV+8 floats per
    // row); HV is 32 or 48 either way, so the same growth rule covers both callers.
    static float* s_scratch[16] = {};
    static unsigned* s_epoch[16] = {};
    static int64_t s_tiles[16] = {};
    int dev = 0;
    (void) cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16) dev = 0;   // the hc8_alloc pattern (the float overload's S2 fix, per device)
    float* scratch = s_scratch[dev];
    unsigned* epoch = s_epoch[dev];
    if (scratch == nullptr || s_tiles[dev] < tiles) {
        if (scratch) { cudaFree(scratch); cudaFree(epoch); }
        scratch = nullptr; epoch = nullptr; s_tiles[dev] = 0;
        if (cudaMalloc((void**) &scratch, (size_t) tiles * GP_TT * (2 * HV + 8) * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &epoch, (size_t) tiles * sizeof(unsigned)) != cudaSuccess) {
            basalt::log::error("basalt", "gdn_gating_proj: scratch allocation failed");
            if (scratch) cudaFree(scratch);
            if (epoch) cudaFree(epoch);
            scratch = nullptr;
            std::exit(1);
        }
        s_scratch[dev] = scratch; s_epoch[dev] = epoch; s_tiles[dev] = tiles;
    }
    if (cudaMemsetAsync(scratch, 0, (size_t) tiles * GP_TT * (2 * HV + 8) * sizeof(float), (cudaStream_t) stream) != cudaSuccess ||
        cudaMemsetAsync(epoch, 0, (size_t) tiles * sizeof(unsigned), (cudaStream_t) stream) != cudaSuccess) {
        basalt::log::error("basalt", "gdn_gating_proj: scratch memset failed");
        std::exit(1);
    }
    if (HV == 32) gdn_gating_proj_kernel<__nv_bfloat16, 32><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K, scratch, epoch);
    else gdn_gating_proj_kernel<__nv_bfloat16, 48><<<grid, 128, 0, (cudaStream_t) stream>>>(xb, w_ab, dt, ssm_a, gate, beta, T, K, scratch, epoch);
    check("gdn_gating_proj");
}

}  // namespace basalt::kernels

#include "dense_ops_attn_prep_entry.cuh"
#include "dense_ops_candidates_entry.cuh"

namespace basalt::kernels {

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream) {
    const int64_t n = T * n_head * HD;
    if (n <= 0) return;
    attn_gate_kernel<<<blocks_for(n), 256, 0, (cudaStream_t) stream>>>(attn, q_full, out, n, n_head);
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<float><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(attn, q_full, n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, __nv_bfloat16, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(attn), reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr,
        nullptr, reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__nv_bfloat16, float, false><<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        attn, reinterpret_cast<const __nv_bfloat16*>(q_full), n_head, nullptr, nullptr,
        reinterpret_cast<__nv_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}

// ---- q8_1 activations back to fp32 ------------------------------------------------------------------------------
// A projection that multiplies fp32 activations by BF16 rows needs the values the q8_1 paths multiply, not the mix's
// own fp32 output: dequantizing the blocks keeps a BF16-weight path comparable with a Q8_0 one bit for bit, at the
// cost of one pass over the rows.
__global__ void dequant_q8_1_rows_kernel(const block_q8_1* __restrict__ xq, float* __restrict__ out, long long n) {
    const long long i = (long long) blockIdx.x * (long long) blockDim.x + threadIdx.x;
    if (i >= n) return;
    const block_q8_1* b = xq + (i >> 5);
    out[i] = __half2float(b->data.d) * (float) b->qs[i & 31];
}

void dequant_q8_1_rows(const void* xq, float* out, int64_t n, void* stream) {
    if (xq == nullptr || out == nullptr || n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    dequant_q8_1_rows_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<const block_q8_1*>(xq), out, (long long) n);
    check("dequant_q8_1_rows");
}


}  // namespace basalt::kernels

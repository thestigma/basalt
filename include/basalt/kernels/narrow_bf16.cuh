// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for a kernel's mma operands.  Device
// code only (no kernel): include from a .cu.
//
// Every E4M3 and E2M1 value is exact in bf16.  `cvt.rn.bf16x2.e4m3x2` and `cvt.rn.bf16x2.e2m1x2` (one instruction
// each) need PTX ISA 9.2, CUDA 13.2: the ptxas of CUDA 13.0 and 13.1 rejects them.  There the codes go to f16x2
// (`cvt.rn.f16x2.*`, also exact) and each half widens through f32 to bf16, which gives the same bits, NaNs included.
// tests/kernels/narrow_bf16_parity.cu compares the two ways on every input.
#pragma once

#include <cuda_runtime.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)  /* Adamant: 13.0 < 13.2 -> the via_f16 fallback */)
#define BASALT_CVT_BF16X2_NARROW 1
#else
#define BASALT_CVT_BF16X2_NARROW 0
#endif

namespace basalt::kernels {

/// f16x2 as bf16x2, for values bf16 holds exactly (each half through f32)
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned f) {
    unsigned h;
    asm("{\n"
        ".reg .f16 l, u;\n"
        ".reg .f32 a, b;\n"
        "mov.b32 {l, u}, %1;\n"
        "cvt.f32.f16 a, l;\n"
        "cvt.f32.f16 b, u;\n"
        "cvt.rn.bf16x2.f32 %0, b, a;\n"
        "}\n"
        : "=r"(h)
        : "r"(f));
    return h;
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 through f16x2
/// `cvt.rn.f16x2.e4m3x2` is sm_89+: below it (the sm_86 port route) the scalar LUT path decodes each E4M3
/// byte to f32 and widens through cvt.rn.bf16x2.f32 -- the same instruction f16x2_bf16x2's tail uses, so
/// every exact E4M3 value (and its NaN pattern) gives the same bf16 bits.
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
    // exact E4M3 -> f32 -> bf16x2, mirroring cvt.rn.f16x2.e4m3x2 + the f16 -> f32 -> bf16 widening:
    // subnormals (e == 0) are m * 2^-9, e15/m7 is the quiet NaN (no infinities in E4M3), the rest
    // are (1 + m/8) * 2^(e-7) built directly in f32 bits (exponent bias 127 - 7 = 120).
    const unsigned s0 = (x & 0x80u) ? 0x8000u : 0u, s1 = (x & 0x8000u) ? 0x8000u : 0u;
    const unsigned e0 = (x >> 3) & 0xFu, m0 = x & 0x7u;
    const unsigned e1 = (x >> 11) & 0xFu, m1 = (x >> 8) & 0x7u;
    float v0, v1;
    if (e0 == 0u)      v0 = (float)m0 * 0.001953125f;                      // 2^-9
    else if (e0 == 15u && m0 == 7u) v0 = __uint_as_float(0x7FC00000u);     // quiet NaN
    else               v0 = __uint_as_float(((e0 + 120u) << 23) | (m0 << 20));
    if (e1 == 0u)      v1 = (float)m1 * 0.001953125f;
    else if (e1 == 15u && m1 == 7u) v1 = __uint_as_float(0x7FC00000u);
    else               v1 = __uint_as_float(((e1 + 120u) << 23) | (m1 << 20));
    if (s0) v0 = -v0;
    if (s1) v1 = -v1;
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(v1), "f"(v0));
    return h;
#else
    unsigned f;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(f) : "h"(v));
    return f16x2_bf16x2(f);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 through f16x2
/// `cvt.rn.f16x2.e2m1x2` is a Blackwell-family instruction (sm_100+; the same instruction the sm_120a
/// `a`-variant targets carry): below it (the sm_86/sm_89 port route) the scalar LUT path decodes each
/// nibble to its exact f32 value (0, .5, 1, 1.5, 2, 3, 4, 6, sign bit 0x80) and widens through
/// cvt.rn.bf16x2.f32 -- the same f32 tail f16x2_bf16x2 uses, so every E2M1 code gives the same bf16 bits.
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned w, unsigned (&h)[4]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    static const float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = (w >> (8 * i)) & 0xFFu;
        const unsigned c0 = b & 7u, c1 = (b >> 4) & 7u;
        const float v0 = (b & 0x08u) ? -kE2M1[c0] : kE2M1[c0];
        const float v1 = (b & 0x80u) ? -kE2M1[c1] : kE2M1[c1];
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h[i]) : "f"(v1), "f"(v0));
    }
#else
    unsigned f[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
        : "r"(w));
#pragma unroll
    for (int i = 0; i < 4; ++i) h[i] = f16x2_bf16x2(f[i]);
#endif
}

/// two E4M3 bytes (the low 16 bits of x, the low byte the lower half) as bf16x2 (exact)
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned x) {
#if BASALT_CVT_BF16X2_NARROW
    unsigned h;
    const unsigned short v = (unsigned short) x;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(h) : "h"(v));
    return h;
#else
    return e4m3x2_bf16x2_via_f16(x);
#endif
}

/// the four bytes of w, each two E2M1 codes (the low nibble the lower half), as bf16x2 times the bf16x2 scale sc (exact:
/// a code times a UE4M3 scale has at most five significant bits)
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned w, unsigned sc, unsigned (&h)[4]) {
#if BASALT_CVT_BF16X2_NARROW
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        ".reg .b32 t0, t1, t2, t3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.bf16x2.e2m1x2 t0, b0;\n"
        "cvt.rn.bf16x2.e2m1x2 t1, b1;\n"
        "cvt.rn.bf16x2.e2m1x2 t2, b2;\n"
        "cvt.rn.bf16x2.e2m1x2 t3, b3;\n"
        "mul.rn.bf16x2 %0, t0, %5;\n"
        "mul.rn.bf16x2 %1, t1, %5;\n"
        "mul.rn.bf16x2 %2, t2, %5;\n"
        "mul.rn.bf16x2 %3, t3, %5;\n"
        "}\n"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w), "r"(sc));
#else
    unsigned t[4];
    e2m1x8_bf16x2_via_f16(w, t);
#pragma unroll
    for (int i = 0; i < 4; ++i) asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(h[i]) : "r"(t[i]), "r"(sc));
#endif
}

}  // namespace basalt::kernels

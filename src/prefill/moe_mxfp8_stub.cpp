// src/prefill/moe_mxfp8_stub.cpp - the MXFP8 prefill host surface without its kernels.
//
// prefill_mxfp8 (src/prefill/moe_mxfp8.cu) needs the sm_89+ e4m3 block-scaled tensor cores, so the
// target is excluded from the sm_86/sm_89 build like prefill_fp4; moe_mmq.cu (v0.8.0, unmodified)
// still references the four entry points its kMxfp8==46 dispatches call. Every path to them is
// unreachable on this port: the qwen4exp engine_run start check refuses type 46 layers at load
// (2ea8c56bc), so no plan ever sets mmq_plan().mx8_any and no Product carries MXFP8 rows -- the
// stubs keep the link with a loud failure if that ever breaks.
//
// hermes_session=local-2ecd1335f7ba96710a3e4d4436ba3a44c78c84a245a97486be2dd2aaff0e5c52 created=2026-12-18 purpose="0.8.0 port MXFP8 carve-out"
#include "basalt/prefill/moe_mxfp8.hpp"

#include <cstdio>
#include <cstdlib>

namespace basalt::prefill::mxfp8 {

void plan_blocks(const int32_t*, int, int32_t*, void*) {
    std::fprintf(stderr, "mxfp8::plan_blocks: MXFP8 prefill needs sm_89+ (excluded from this build)\n");
    std::abort();
}

void quantize_rows(const float*, const int32_t*, int64_t, int64_t, int64_t, void*, void*) {
    std::fprintf(stderr, "mxfp8::quantize_rows: MXFP8 prefill needs sm_89+ (excluded from this build)\n");
    std::abort();
}

void swiglu_clamped_quantize(const float*, const float*, int64_t, int64_t, float, void*, void*) {
    std::fprintf(stderr, "mxfp8::swiglu_clamped_quantize: MXFP8 prefill needs sm_89+ (excluded from this build)\n");
    std::abort();
}

void run(const Product&, void*) {
    std::fprintf(stderr, "mxfp8::run: MXFP8 prefill needs sm_89+ (excluded from this build)\n");
    std::abort();
}

}  // namespace basalt::prefill::mxfp8

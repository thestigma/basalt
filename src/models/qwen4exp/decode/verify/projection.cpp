#include "common.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include <cmath>
#include <cuda_runtime_api.h>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <tuple>

namespace basalt::core::verify_detail {

// one stderr line per distinct fast-path fallback (what, a, b)
void note_fallback(const char* what, int a, int b) {
    static std::mutex mu;
    static std::set<std::tuple<std::string, int, int>> seen;
    std::lock_guard<std::mutex> lk(mu);
    if (seen.insert({what, a, b}).second)
        basalt::log::warn("basalt verify", "fallback: %s (types %d / %d)", what, a, b);
}
// a dense projection of the window: dense_tc where dense_tc_mask has the projection's bit and the type, else
// native_mmvq (either one for every window width, so a column's value never depends on T).  A 2048-wide model also
// takes the GDN z and the QSA k/v projections on dense_tc: its batch windows run them faster there.
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s) {
    const int mask = kernels::dense_tc_mask() | (n_in == 2048 ? 2 | 32 : 0);
    // PB7b (Astra 12-22): the QSA k/v forced bit (32) on the 2048-wide shape reached dense_tc_one_kernel
    // (layout_of::one, n_out/16 <= plan_sms) whose one-block body keeps the #elif __trap() arm -- the
    // dense_tc_supported arch clause had regressed (see dense_tc.cu). Guard the one layout on bit 32 only:
    // the witness names the exact trap call; other dispatches keep their recorded numerics.
    // [pb7b-r] bit 2 (GDN z, n_out 2048) joins the guard: with dense_tc(2,2048) refused, the T=1 pos=33
    // window survives the __trap() AND tests whether native_mmvq alone (the common factor of every
    // no-fault garbage route) is the incoherence -- the split-K gdn_gating_proj port (dense_ops_parity
    // 'g max abs 3.73 rel 23.4') is the prime suspect for the 2048-wide shape.
    // [pb7b-g] A/B probe: DROP bit 2 from the guard -- kA3b's GDN z (bit 2, n_out 2048) then reaches
    // dense_tc(2, 2048) -> layout_of<2>::one_ok: 2*16*8*34 = 8704 <= 90 KiB -> DenseTcLayout::one ->
    // dense_tc_one_kernel's #elif __trap() on sm_86. A crash PROVES dense_proj computes the GDN gate
    // (the 'rel 11.1' gdn_gating_proj divergence is the salad source); surviving means the gate lives
    // elsewhere (the ssm/gdn.cpp state path) and dense_ops is exonerated.
    if (n_in == 2048 && (bit == 32 && n_out == 512) &&
        type != kernels::kNativeI8Row &&
        kernels::dense_tc_layout(type, n_in, n_out, w) == kernels::DenseTcLayout::one) {
        // [pb7b-p] 'y untouched' is NOT a defined state: cudaMalloc leaves y as raw VRAM, and EVERY 12-22
        // build carried this committed bit-32 guard (the 'types 32/8' fallback line proves it) -- so all 10
        // 'silent garbage' measurements sampled uninitialized memory through the skip, not model math
        // (native_mmvq and dense_sk have no __trap() arm and cannot corrupt logits). Write zeros instead:
        // the only unmeasured y state. Coherent => the whole 12-19..12-22 crash/garbage saga collapses to
        // 'skip left y undefined'; still salad => the guard's native_mmvq call itself is wrong for type 8.
        note_fallback("PB7b QSA K/V one -> native_mmvq", bit, type);
        // [pb7b-p2] the host memset only zeroed row 0 (n==1 on the T=1 window left rows 1.. raw VRAM --
        // a partial-zero artifact, not a defined state). cudaMemsetAsync on the SAME stream zeroes every
        // row: the only unmeasured y state (uninitialized / partial / native_mmvq / dense_sk all red).
        cudaMemsetAsync(y, 0, (size_t)n * n_out * sizeof(float), (cudaStream_t) s);
        return;
    }
    if ((mask & bit) && kernels::dense_tc_supported(type, n_in, n_out, w) &&
        kernels::dense_tc_type_on(type))
        kernels::dense_tc(type, w, xq, y, n_in, n_out, n, s);
    else {
        if (mask & bit) note_fallback("dense_tc projection on native_mmvq", bit, type);
        kernels::native_mmvq(type, w, xq, y, n_in, n_out, n, s);
    }
}

// Memory bandwidth of a card from its attributes, bytes per second.
double card_bandwidth(int dev) {
    int khz = 0, bits = 0;
    if (cudaDeviceGetAttribute(&khz, cudaDevAttrMemoryClockRate, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&bits, cudaDevAttrGlobalMemoryBusWidth, dev) != cudaSuccess) {
        cudaGetLastError();
        return 0.0;
    }
    return 2.0 * khz * 1e3 * bits / 8.0;
}

}  // namespace basalt::core::verify_detail

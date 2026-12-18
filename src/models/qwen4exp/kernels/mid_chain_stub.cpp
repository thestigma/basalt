// src/models/qwen4exp/kernels/mid_chain_stub.cpp - the mid chain's init without its kernels.
//
// mid_chain.cu (the persistent GDN-middle kernel, TMA/mbarrier phase hand-off in attn_chain_kernel.cuh) stays
// excluded from the sm_86/sm_89 build below sm_89 AND above: the verify path re-derivation (step 5, 518b3173's
// deltas) removed every mid_chain reference from the record path, so mid_chain_supported/mid_chain_out_exact/
// mid_chain_run have no callers left. v0.8.0's Verifier::prepare_device() does call mid_chain_init(), so this
// stub keeps the link: it registers nothing, the same no-op the excluded TU's init performs on an unsupported card.
//
// hermes_session=local-2ecd1335f7ba96710a3e4d4436ba3a44c78c84a245a97486be2dd2aaff0e5c52 created=2026-12-18 purpose="0.8.0 port mid_chain carve-out"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"

namespace basalt::kernels {

void mid_chain_init() {}

}  // namespace basalt::kernels

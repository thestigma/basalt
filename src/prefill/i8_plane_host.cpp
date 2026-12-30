// src/prefill/i8_plane_host.cpp - the plane layout of an int8 matrix, without the tensor-core product.
//
// prefill_i8 (i8_gemm.cu) needs the sm_90a+ block-scaled mma forms its W8A8 product uses, so the target is
// excluded from the sm_86/sm_89 build like prefill_fp4. The plane *layout* is pure host arithmetic, and qwen4exp
// sizes its activation planes with it (dense_w8a8.cu, gdn.cpp): the same expressions i8_gemm.cu uses, kept in
// sync there (scale_off is the 16-byte-padded codes region, then one FP32 scale per row).
//
// 0.8.0 port update: the PB5-era archive set (check_kernel_stack) keeps prefill_i8 in the sm_86 build, so
// i8_gemm.cu's own exports (scale_off :527, plane_bytes :665, plane_scales :667) are the single definition and
// this host twin keeps only the file-local scale_off. An LNK2005 on qwen4exp_dmtp_forward_test proved both
// copies were being linked.
//
// hermes_session=local-85cbfbbb3cb2933af6b13eef1575dd5871099253926ee713fee92d4218eb579f created=2026-12-08 purpose="Rebase step 4 i8 layout carve"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill::i8 {

namespace {
std::size_t scale_off(int64_t rows, int64_t cols) { return ((std::size_t) rows * (std::size_t) cols + 15) & ~(std::size_t) 15; }
}  // namespace

}  // namespace basalt::prefill::i8

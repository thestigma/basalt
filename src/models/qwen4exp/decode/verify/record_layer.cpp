#include "common.hpp"
#include "record.hpp"
#include "expert_plan.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"   // [pb7c-o] hc_fp8_mix_has (basalt:: scope)
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/models/qwen4exp/kernels/ple_dev.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include "basalt/models/qwen4exp/kernels/native_ple_postops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ple.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_fused.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <algorithm>
#include <exception>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// --exp hc_pf_next: a read ends by pulling the next read's int8-row w_down and w_up into L2 (the weights are constant data), so
// the next read's dependent hops run against L2 rather than DRAM
static void hc_pf_next(basalt::kernels::HcFusedArgs& h, const WeightRef* wd, const WeightRef* wu) {
    static const bool on = basalt::core::exp_flag("hc_pf_next", 0) != 0;
    if (!on || wd == nullptr || wu == nullptr || wd->i8 == nullptr || wu->i8 == nullptr) return;
    const size_t db = (size_t) wd->ne0 * (size_t) wd->ne1, ub = (size_t) wu->ne0 * (size_t) wu->ne1;
    if ((const char*) wd->i8_scales != (const char*) wd->i8 + db || (const char*) wu->i8_scales != (const char*) wu->i8 + ub) return;
    h.pf[1] = wd->i8; h.pf_bytes[1] = db + (size_t) wd->ne1 * 4;
    h.pf[2] = wu->i8; h.pf_bytes[2] = ub + (size_t) wu->ne1 * 4;
}

// pre(sidx): up to the ring
bool Verifier::WindowRecorder::pre(size_t sidx) {
    using namespace basalt::kernels;
    const LoopStep& stp = loop_plan[sidx];
    const int64_t l = stp.layer;
    const int pass = stp.pass;
    const int n = T;
    stamp(l, 0);
    if (stp.save_anchor_before) {
        cudaMemcpyAsync(v_.R_anchor_, Rt(0), (size_t) n * HC * N * sizeof(float), cudaMemcpyDeviceToDevice, cs);
    }
    if (stp.run_workspace_entry) {
        loop_workspace_entry(v_.R_anchor_, v_.R_mprev_, Rt(0), pass - 1, n, cs);
    }
    if (stp.run_cross_pass_mixer) {
        loop_cross_pass_mixer(Rt(0), v_.R_mprev_, Rt(0), pass - 1, stp.core_step, n, cs);
    }
    const LayerView v(wt, l);
    const char* pfx[2] = {"hc_attn_", "hc_ffn_"};
    const WeightRef *wn[2], *wd[2], *wu[2], *wi[2];
    for (int h = 0; h < 2; ++h) {
        wn[h] = need(v, (std::string(pfx[h]) + "norm.weight").c_str(), err);
        wd[h] = need(v, (std::string(pfx[h]) + "down.weight").c_str(), err);
        wu[h] = need(v, (std::string(pfx[h]) + "up.weight").c_str(), err);
        wi[h] = need(v, (std::string(pfx[h]) + "inject.weight").c_str(), err);
        if (!wn[h] || !wd[h] || !wu[h] || !wi[h]) return false;
    }
    // the previous step's FFN write, folded into this step's first read (a control vector or loop materialization
    // after it has already applied it)
    bool pending = loop_on ? stp.pending_before && sidx > 0 && !cvec().covers(loop_plan[sidx - 1].layer)
                           : l > 0 && !cvec().covers(l - 1);
    if (comb_def && !(dec_hc && pending && !(l == 1 && pass == 0 && ple_on))) flush_comb();
    if (l == 1 && pass == 0 && ple_on) {
        if (!ple_side && v_.ple_dev_ != nullptr && !v_.batch_rec_) {   // --exp ple_dev: no host rows to wait for
            ple_dev_gather(*v_.ple_dev_, v_.tok_, v_.m_pprev_, (int) T, v_.ple_, cs);
        } else if (!ple_side) {
            if (v_.lb_ == 1) {
                if (!v_.batch_rec_) wait_flag_ge(v_.m_flag_ + 8, 1, cs);
            } else if (v_.ar_on() || dm) {
                wait_flag_ge(v_.m_flag_, 1, cs);
            }
            copy_from_mapped(v_.ple_, v_.m_ple_, (int64_t) T * N, cs);
        }
        // the rows' write, post-ops, history advance and snapshots in two launches, the value projection on the side
        // stream beside the key's
        cudaStream_t pside = v_.sh_hi_ != nullptr ? v_.sh_hi_ : v_.sh_cs_;
        const bool ple_fork = !v_.prof_on_ && pside != nullptr && v_.ev_fork_ != nullptr &&
                         l - v_.lb_ >= 0 && (size_t) (l - v_.lb_) < v_.ev_join_.size() && v_.ev_join_[(size_t) (l - v_.lb_)] != nullptr;
        if (ple_side) {
            cudaStreamWaitEvent(cs, v_.ev_ple_join_, 0);
        } else {
            try {
                if (ple_fork) {
                    cudaEventRecord(v_.ev_fork_, cs);
                    cudaStreamWaitEvent(pside, v_.ev_fork_, 0);
                    bf16_gemv_fp32_mmvf_multi(v_.ple_, N, ss.ple.w.value_bf16,
                                              v_.z_, N, N, N, n, pside);
                    cudaEventRecord(v_.ev_join_[(size_t) (l - v_.lb_)], pside);
                }
                ple_key_rows(v_.ple_, n, ss.ple.w, v_.xn_, v_.ple_q8_, cs);
                if (ple_fork) cudaStreamWaitEvent(cs, v_.ev_join_[(size_t) (l - v_.lb_)], 0);
                else bf16_gemv_fp32_mmvf_multi(v_.ple_, N, ss.ple.w.value_bf16,
                                               v_.z_, N, N, N, n, cs);
            } catch (const std::exception& e) {
                err = std::string("verify PLE multi: ") + e.what();
                return false;
            }
        }
        PleWindowArgs pa;
        pa.R = Rt(0); pa.block_out = v_.bo_; pa.inject = v_.inj2_;
        pa.key = ple_side ? v_.ple_key_ : v_.xn_;
        pa.value = ple_side ? v_.ple_val_ : v_.z_;
        pa.history = v_.batch_rec_ ? v_.ple_work_ : ss.ple.hist; pa.segs = v_.batch_rec_ ? v_.segb_ : nullptr;
        pa.hist_snap = v_.hist_snap_; pa.scratch = v_.ple_win_; pa.T = n;
        try {
            native_ple_window(pa, ss.ple.w, cs);
        } catch (const std::exception& e) {
            err = std::string("verify PLE window: ") + e.what();
            return false;
        }
        pending = false;
    }
    auto gr_read_group = [&](int half, bool apply, float* inj_prev, float* inj_out) {
        std::vector<FusedGrArgs> fa((size_t) std::max(T, 1));   // a window may be wider than one read's tile
        for (int t = 0; t < T; ++t) {
            FusedGrArgs& a = fa[t];
            a.R = Rt(t); a.R_out = Rt(t); a.apply = apply;
            a.bo_prev = v_.bo_ + t * N; a.inj_prev = inj_prev + t * HC;
            a.w_norm = (const float*) wn[half]->data; a.w_down = (const uint16_t*) wd[half]->data;
            a.w_up = (const uint16_t*) wu[half]->data; a.w_inject = (const uint16_t*) wi[half]->data;
            a.eps = EPS; a.lo = v_.lo_ + t * g.hc_lr; a.rs = v_.rs_ + t * HC;
            a.inject_out = inj_out + t * HC; a.mixed = v_.mixed_ + t * N;
        }
        fused_gr_read_multi(fa.data(), n, v_.xn_, cs, v_.prof_on_ ? v_.prof_ : nullptr,
                            (int) (l * kProfPer + (half == 0 ? 27 : 30)));
    };
    auto hc_args = [&](int half, bool apply, float* inj_prev, float* inj_out) {
        HcFusedArgs h;
        h.n_embd = (int) N;
        h.T = n; h.R = Rt(0); h.R_out = Rt(0); h.apply = apply;
        h.bo_prev = v_.bo_; h.inj_prev = inj_prev;
        h.w_norm = (const float*) wn[half]->data; h.w_down = (const uint16_t*) wd[half]->data;
        h.w_up = (const uint16_t*) wu[half]->data; h.w_inject = (const uint16_t*) wi[half]->data;
        h.eps = EPS; h.lo = v_.lo_; h.rs = v_.rs_; h.inject_out = inj_out;
        h.mixed = v_.mixed_; h.xn = v_.xn_;
        // the pack's int8-row copies (dense_i8: scales right after the codes), both or neither
        const auto after = [](const WeightRef* w) {
            return w->i8 != nullptr && (const char*) w->i8_scales == (const char*) w->i8 + (size_t) w->ne0 * (size_t) w->ne1;
        };
        if (after(wd[half]) && after(wu[half])) {
            h.i8_down = (const int8_t*) wd[half]->i8;
            h.i8_up = (const int8_t*) wu[half]->i8;
        }
        return h;
    };
    const bool read_q8 = dec_hc && hc_fused_q8_rows_ok();
    const WeightRef* w_router = v.get("ffn_gate_inp.weight");
    const bool router_multi = w_router != nullptr && native_router_supported(NE, K);
    const bool router_hc = router_multi && NE == 512 && K == 10;   // the fused hc read's router is built for 512 experts, 10 picks
    const bool has_gate_l = loop_on && loop_adapter().has_lora(pass, l, LoopTarget::kMoeGate);
    const bool has_sh_l = loop_on && loop_adapter().has_sh_lora(pass, l);
    // the fused read's multi-row router has no place for the MoE-gate LoRA delta: layers that carry one
    // route through the separate path instead (PR #1219's gate, restated for the fused-router structure)
    const bool fuse_router = router_hc && !has_gate_l;
    const bool has_gdn_l = loop_on && !is_qsa_layer(g, l) && loop_adapter().has_gdn_lora(pass, l);
    const bool has_qsa_l = loop_on && is_qsa_layer(g, l) &&
                           (loop_adapter().has_lora(pass, l, LoopTarget::kQsaQ) ||
                            loop_adapter().has_lora(pass, l, LoopTarget::kQsaK) ||
                            loop_adapter().has_lora(pass, l, LoopTarget::kQsaV) ||
                            loop_adapter().has_lora(pass, l, LoopTarget::kQsaO));
    // the GDN mixer split by key head: the layer's q8_1 rows and a doorbell for the peer's key heads; in a batch
    // window CUDA0 runs the whole layer and the doorbell only passes
    const bool gs_ring = dm && v_.gs_nk0_ > 0 && !is_qsa_layer(g, l);
    const bool gs_split = gs_ring && !v_.batch_rec_;
    if (!v_.batch_rec_ && n == 1 && !is_qsa_layer(g, l)) {   // the commit passes the layers the window wrote in place
        std::vector<uint8_t>& ip = v_.in_place_[v_.ar_off_ ? 1 : 0];
        const size_t gi = (size_t) gdn_idx[(size_t) l];
        if (ip.size() <= gi) ip.resize(gi + 1, 0);
        ip[gi] = 0;
    }
    {
        // the read's first kernel follows a combine, copy or wait: a plain launch, except after the device-planned
        // tail's combine kernel (PDL2) or the tensor-core experts' last kernel (down, or the window's combine)
        const bool loop_prep = stp.save_anchor_before || stp.run_workspace_entry || stp.run_cross_pass_mixer ||
                               (sidx > 0 && loop_plan[sidx - 1].materialize_after);
        const bool after_tiles = sidx > 0 && !dm && v_.ar_on() && v_.tile_layer(loop_plan[sidx - 1].layer) &&
                                 !cvec().covers(loop_plan[sidx - 1].layer);
        const bool after_kernel = pdl && (dm || after_tiles) && dec_hc && sidx > 0 && !loop_prep &&
                                  !(l == 1 && pass == 0 && ple_on);
        PdlScope ps(pdl, !after_kernel);
        if (dec_hc) {
            HcFusedArgs h = hc_args(0, pending, v_.inj2_, v_.inj_);
            if (read_q8) h.xq = v_.xq_;
            if (comb_def) {   // the previous layer's combine, formed where its write is read
                h.c_parts = v_.parts_; h.c_w = v_.w_; h.c_shared = v_.shared_; h.c_k = (int) K;
                comb_def = false;
            }
            // the GDN qkv+z pair kernel follows (dense_tc_pair_mask & 16): its blocks start on the SMs the read leaves
            h.next_early = read_q8 && !has_gdn_l && (kernels::dense_tc_pair_mask() & 16) &&
                           !is_qsa_layer(g, l) && dec_gdn_rec_supported((int) N) && n <= kVerifySegMaxT &&
                           dec_gdnf_mode() != 0;
            // a QSA layer's query projection follows (qsaf_wide path): its blocks start with the read
            if (read_q8 && !has_qsa_l && is_qsa_layer(g, l) && N == 2560 && n <= kVerifySegMaxT) {
                const QsaState& st0 = ss.qsa_states[stp.qsa_slot];
                h.next_early = ((st0.kv_int8 && !st0.kv_rot && !st0.kv_hybrid && !st0.kv_q4) ||
                                (st0.kv_q4 && st0.kv_rot)) &&
                               qsa_dec_fused_supported(s) &&
                               v_.qs_[0] != nullptr;
            }
            h.pf[0] = wn[1]->data; h.pf_bytes[0] = (size_t) HC * N * sizeof(float);
            hc_pf_next(h, wd[1], wu[1]);
            {   // --exp head_pf=MB: the last layer's first read pulls the head's first rows into L2, which the screen reads first
                static const int64_t head_pf_mb = basalt::core::exp_flag("head_pf", 0);
                if (head_pf_mb > 0 && l == g.n_layers - 1 && v_.head_ != nullptr && v_.head_->weights() != nullptr) {
                    h.pf[3] = v_.head_->weights();
                    h.pf_bytes[3] = (size_t) head_pf_mb << 20;
                }
            }
            // [pb7c-o] Sol r7 §4: the oracle replay's input snapshot -- the FIRST layer-0
            // pass-0 T=1 read in the HC8 form (i8 copies null, no FP8 mix; apply=false =>
            // R_out/bo_prev/inj_prev stay null on the reference). The copies MUST be here:
            // at run_end the production buffers are reused by later layers. PDL is off under
            // --profile, so these follow the producer in ordinary stream order.
            static const bool orc = getenv("ADAMANT_PB7_ORACLE") != nullptr;
            static const bool mix = getenv("ADAMANT_PB7_MIX") != nullptr;
            const bool orc_on = orc && v_.oracle_dev_ != nullptr && l == 0 && pass == 0 && n == 1 && !h.apply &&
                                !v_.batch_rec_ &&
                                h.i8_down == nullptr && h.i8_up == nullptr && !hc_fp8_mix_has(h.w_down);   // [pb7c-o fix A] no capture-time one-shot: the nodes record into every eligible graph
            const bool mix_on = mix && v_.mix_witness_ != nullptr && l == 0 && pass == 0 && n == 1 && !h.apply && !v_.batch_rec_;
            if (mix_on)
                h.mix_witness = v_.mix_witness_;   // [pb7c-mix] the two-column up-projection witness
            if (orc_on) {
                float* d = v_.oracle_dev_;   // layout: R 8192 | fused(rs4 lo256 inj4 mixed2048)=2312 | oracle 2312 | xq 3*2304B
                // [pb7c-o fix2] Sol r10 §4 identity witness: the device token the recorded read
                // really processed, copied immediately before the R_ snapshot (compared against
                // last_tokens_[0] at replay -- eliminates 'which request owned this snapshot').
                cudaMemcpyAsync(v_.oracle_tok_dev_, v_.tok_, sizeof(int32_t), cudaMemcpyDeviceToDevice, cs);
                // [pb7c-o fix3] R-aliasing isolation: h.R == Rt(0) == v_.R_ + 0 for T=1; copy
                // the OWNED base pointer directly -- if the snapshot becomes nonzero the graph
                // node's h.R operand (not the buffer) was the stale operand.
                cudaMemcpyAsync(d, v_.R_, 8192 * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                v_.oracle_w_norm_ = h.w_norm; v_.oracle_w_down_ = h.w_down;
                v_.oracle_w_up_ = h.w_up; v_.oracle_w_inject_ = h.w_inject; v_.oracle_eps_ = h.eps;
            }
            hc_fused_read(h, cs);
            if (mix_on) cudaMemsetAsync(v_.mix_ready_d_, 1, sizeof(uint32_t), cs);   // [pb7c-mix fix] executed-graph marker (the oracle's ready pattern)
            if (orc_on) {
                float* d = v_.oracle_dev_;
                cudaMemcpyAsync(d + 8192, h.rs, 4 * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                cudaMemcpyAsync(d + 8196, h.lo, 256 * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                cudaMemcpyAsync(d + 8452, h.inject_out, 4 * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                cudaMemcpyAsync(d + 8456, h.mixed, 2048 * sizeof(float), cudaMemcpyDeviceToDevice, cs);
                cudaMemcpyAsync(reinterpret_cast<unsigned char*>(d) + (8192 + 2 * 2312) * sizeof(float), h.xq, 2304, cudaMemcpyDeviceToDevice, cs);   // [pb7c-o fix D0] the OLD form indexed d (float*) by BYTES: xq copied 18,368 B past the block's end
                cudaMemsetAsync(v_.oracle_ready_d_, 1, sizeof(uint32_t), cs);   // [pb7c-o fix B] the executed graph publishes the marker
            }
        } else {
            gr_read_group(0, pending, v_.inj2_, v_.inj_);
        }
    }
    stamp(l, 1);
    if (l == 0) tok(1, v_.mixed_, (int64_t) n * N);   // [pb7c-t] stage 1: the attention/GDN HC read's mixed rows
    // the block drafter's taps of layer l - 1: layer l's block input (the hc read's mixed rows), what the drafter was
    // trained on. Under a loaded loop only the pass-0 visit holds the pass-chain's rows for that layer - a
    // re-visit of the core's first layer would overwrite the tap of layer core_start - 1 with pass-1 rows.
    for (size_t k = 0; k < v_.df_layers_.size() && v_.df_taps_ != nullptr && (pass == 0 || !loop_on); ++k)
        if (v_.df_layers_[k] + 1 == l)
            cudaMemcpy2DAsync(v_.df_taps_ + k * N, (size_t) v_.df_ld_ * sizeof(float), v_.mixed_, (size_t) N * sizeof(float),
                              (size_t) N * sizeof(float), (size_t) n, cudaMemcpyDeviceToDevice, cs);
    if (gs_ring) {
        if (!read_q8) native_quantize_q8_1(v_.mixed_, v_.xq_, (int) N, n, cs);
        const int64_t r = (int64_t) sidx;
        dec_moe_mix_publish(v_.xq_, v_.mixed_, n, (int) N, v_.gs_m_xq_ + (size_t) r * v_.dm_->xq_stride,
                            v_.gs_m_x_ + (size_t) r * v_.dm_->x_stride, v_.dm_->m_w + 48, (uint32_t) (r + 1), gs_split, cs);
    }
    // the step-9 v48 graph-dump cut, SCOPED: skip the :216 wait ONLY for windows that fork
    // the lazy commit (v_.lz_pending_ names the pending lazy commit the :104 branch forks;
    // the pre-cut 07:24/09:15 runs captured T=1..T=8 with identical :216 code, so the
    // failing captures are the FORKING ones -- v24/v30/v41/v47 always fired the live guard
    // and v45's !pdl_rec_ never did; lz_pending_ is the untested discriminator). The
    // forking window drops the cycle's back-edge (combine(33) <- ... <- commit_finish <-
    // lz_join_ <- commit(33) <- cseen(33) <- combine(33), edge-by-edge in the dumps);
    // non-forking windows (T=1 first) stay byte-identical to the 09:15 green shape
    if (lz_open) {
        // the step-9 v50 graph-dump cut: the v46 ev_join_[l] fork PROVED capture-safe
        // at 11:39 (HTTP=500 layer-33 wedge = the pre-cut failure class, NO 'unjoined
        // work'), so the :216 back-edge wait is skipped for the forking window -- the
        // dump cycle (combine(33) <- ... <- commit_finish <- lz_join_ <- commit(33) <-
        // cseen(33) <- combine(33)) loses its cs_ anchor edge while the v46 fork keeps
        // lz_s_ starting at the post()-tail ev_join_[l], ABOVE the combine's transitive
        // cs_ predecessors (verify-T*.dot hop 9: rec_kernel -> gdn -> ... -> combine)
        cudaStreamWaitEvent(cs, v_.lz_join_, 0);   // v109d: the TRUE pre-cut first arm
                                                     // (v72's 'both :216 waits back to
                                                     // pre-cut' replaced only the second
                                                     // arm -- the v54 !pdl_rec_ scoped skip
                                                     // survived the v72b-v109c chain, so
                                                     // every 'baseline' run 13:21-16:11
                                                     // actually skipped :216 on the
                                                     // plain-PDL pass: the v65 shape. The
                                                     // v49 11:39/v71 13:16 pre-cut reading
                                                     // is re-verified by the next smoke.)
                                                     // on the v53 mapped-epoch base -- the
                                                     // control at 11:58 proved the mapped
                                                     // h_commit_ read innocent (identical
                                                     // v49 wedge), so the skip is the sole
                                                     // remaining replay-class lever
        // the step-9 v72: BOTH :216 waits back to the EXACT pre-cut statement (the v65
        // scoped skip on the v64 lz_fork_ edge wedged at 12:54, and v49's 11:39 / v54's
        // 12:03 / v71's 13:16 prove the skip is the sole surviving trigger across every
        // fork edge, cseen allocation and read/write class) -- this is the clean v49
        // baseline (v46 fork + v53 mapped epoch + v60 dumps + v59/v67/v70 witnesses,
        // v71 device cseen) for the next lever: the cycle must break at the COMMIT side
        // the step-9 v80: the :216 wait skipped with the VERIFIED-LIVE flag (v72b's
        // pre-cut baseline: v46 ev_join_ fork + v53 mapped epoch + v71 device cseen + v60
        // dumps + v74-v79 witnesses) -- the untested mirror of v73 (v65 guarded :216 with
        // the tail guarded; v73 guarded the tail with :216 pre-cut): the mid-window
        // back-edge drops while the run()-tail :54 join keeps the side stream joined for
        // EndCapture, and v49's 11:39 proves the ev_join_ fork edge itself completes
        // (join[32]='r'), so the commit's start is satisfied without the mid-window drain
        // the step-9 v82: the :216 wait back to pre-cut (v81's 14:10 'unjoined work'
        // re-proves the mid-window skip breaks EndCapture; the v46/v49/v72b line shows
        // ONLY the :54-tail skip joins) -- the v73 shape + v81's :240 ev_ring_join_ guard
        cudaStreamWaitEvent(cs, v_.lz_join_, 0);
        v_.lz_forked_ = true;
        lz_open = false;
    }
    float* xm = v_.mixed_;
    try {
        if (!is_qsa_layer(g, l)) {
            if (!gdn(stp, v, read_q8, gs_split)) return false;
        } else {
            if (!qsa(stp, v, read_q8)) return false;
        }
    } catch (const std::exception& e) {
        err = "verify layer " + std::to_string(l) + ": " + e.what();
        return false;
    }
    if (gs_split)   // the peer's key heads added after CUDA0's
        dec_moe_mix_combine(v_.dm_->m_w + 52, (uint32_t) (sidx + 1), v_.gs_m_part_, v_.bo_, n * (int) N, cs);
    else if (gs_ring)
        dec_moe_mix_wait(v_.dm_->m_w + 52, (uint32_t) (sidx + 1), cs);
    if (ple_side && l == 0 && pass == 0 && !ple_fork()) return false;   // after layer 0's middle: before layer 1's join
    stamp(l, 16);
    // [pb7c-f] the layer's attention/GDN output as the FFN read sees it: the residual branch's
    // output rows (bo_) and the mixer's mixed rows, at the CPU reference's stage boundary.
    stage(l, 16, v_.bo_, (int64_t) n * N);
    if (l == 0) tok(16, v_.bo_, (int64_t) n * N);   // [pb7c-t] stage 16: layer-0 out-projection rows
    bool routed = false;   // the fused read ran the router too
    // the step-9: the guard must test the stream it RECORDS on (:239 picks sh_hi_ when non-null) --
    // checking sh_cs_ while recording on sh_hi_ lets a null sh_hi_ (degenerate init) record nowhere
    // and the :200 wait hang on a never-recorded event (Qwen4Max 4: silent capture rewiring).
    const bool sh_fork = !v_.prof_on_ && (v_.sh_hi_ != nullptr || v_.sh_cs_ != nullptr) && v_.ev_fork_ != nullptr &&
                         l - v_.lb_ >= 0 && (size_t) (l - v_.lb_) < v_.ev_join_.size() &&
                         v_.ev_join_[(size_t) (l - v_.lb_)] != nullptr;
    cudaStream_t sh_stream = sh_fork ? (v_.sh_hi_ != nullptr ? v_.sh_hi_ : v_.sh_cs_) : cs;
    // the ring on its own stream, forked after the router, joined where the side branch is
    const bool pk_ring = dm && sh_fork && sh_stream == v_.sh_hi_ && v_.ring_hi_ != nullptr;
    ring_fork = pk_ring;
    // the read writes the q8_1 rows, post's gate/up launch plans CUDA0's share
    glue_on = false;
    if (pk_ring && v_.dm_->ptab0 != nullptr && dec_hc && fuse_router && hc_fused_q8_rows_ok() && n <= kVerifySegMaxT) {   // (the read's published counts are one tile's)
        const auto& f = basalt::kernels::cpu::expert_layout().fmt[(size_t) l];
        glue_on = v_.dm_->vram < 0 && v_.tile_type(l) == 0 && dec_moe_glue_ok(native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type));
        if (!glue_on && f.gu_act != basalt::kernels::cpu::kNativeActF32)   // float-row layers have no glue by design
            note_fallback("glue off for the layer's experts", f.gu_type, f.d_type);
    }
    // the read's router items also dot the shared expert's gate input and write its q8_1 rows: its side branch is
    // its three projections (gate and up side by side), and post's combine applies the gate
    const WeightRef* w_gi = v.get("ffn_gate_inp_shexp.weight");
    sh_read = glue_on && !has_sh_l && w_gi != nullptr && w_gi->bytes == (uint64_t) N * 2 && ((uintptr_t) w_gi->data & 15u) == 0;
    {
        PdlScope ps(pdl);   // after the out projection's kernel
        if (dec_hc) {
            HcFusedArgs h = hc_args(1, true, v_.inj_, v_.inj2_);
            // the router's launch follows (PDL, its blocks wait for the read): its blocks start with the read
            if (pdl && !fuse_router && router_multi && !g.dense()) h.next_early = true;
            if (fuse_router) {
                h.w_router = (const uint16_t*) w_router->data;
                h.logits = v_.logits_; h.ids = v_.ids_; h.weights = v_.w_;
                if (glue_on) {   // the ring's block starts with the read and follows its counts
                    h.xq = v_.nat_xq_;
                    h.pub_ctr = v_.dm_->pub + 4 * (int64_t) sidx;
                    h.next_early = true;
                }
                if (sh_read) {
                    h.w_gate_sh = (const uint16_t*) w_gi->data;
                    h.gate_sh = v_.sh_g_;
                    h.xq_sh = v_.sh_xq_;
                }
                routed = true;
            }
            const WeightRef* next_norm = nullptr;
            // the next step's norm, or at a stage's last step the next stage's first physical layer (stock's
            // l + 1: the boundary layer lives on the next card, but its norm rows are a prefetch target only);
            // only the model's final step prefetches the output head's norm
            if (sidx + 1 < loop_plan.size()) next_norm = LayerView(wt, loop_plan[sidx + 1].layer).get("hc_attn_norm.weight");
            else if (v_.le_ < g.n_layers) next_norm = LayerView(wt, l + 1).get("hc_attn_norm.weight");
            else next_norm = wt.find("output_hc_norm.weight");
            if (next_norm != nullptr) { h.pf[0] = next_norm->data; h.pf_bytes[0] = (size_t) HC * N * sizeof(float); }
            if (l + 1 < g.n_layers) {
                const LayerView nv(wt, l + 1);
                hc_pf_next(h, nv.get("hc_attn_down.weight"), nv.get("hc_attn_up.weight"));
            }
            hc_fused_read(h, cs);
        } else {
            gr_read_group(1, true, v_.inj_, v_.inj2_);
        }
    }
    if (g.dense()) return dense_ffn(l, v);   // the feed-forward is a gated MLP: no router, experts or side branch
    if (sh_fork) {
        cudaEventRecord(v_.ev_fork_, cs);
        cudaStreamWaitEvent(sh_stream, v_.ev_fork_, 0);
        if (sh_read) cudaStreamWaitEvent(v_.sh_hi2_, v_.ev_fork_, 0);
    }
    // the window's rows routed in 2 launches (one router GEMV reading the weight once, one top-10) instead of 2
    // per token; every row's arithmetic is the single-token call's
    // the zero-doorbell graph's plan written by the router's own launch
    const bool route_planned = !routed && router_multi && !dm && v_.ar_on() && n * (int) K <= kRoutePlanMax;
    // the shared expert's gate input as one more row of the router's launch (the same input, each output's own bits);
    // not where the shared expert's fused one-token kernel dots it
    const WeightRef* w_sg = v.get("ffn_gate_shexp.weight");
    const WeightRef* w_su = v.get("ffn_up_shexp.weight");
    const WeightRef* w_sd = v.get("ffn_down_shexp.weight");
    const bool sh_pair = !routed && router_multi && !sh_read && w_gi != nullptr && w_gi->bytes == (uint64_t) N * 2 &&
                         ((uintptr_t) w_gi->data & 3u) == 0 && w_sg && w_su && w_sd &&
                         !(n == 1 && native_shexp_q6k_ok(w_sg->native_type, w_su->native_type, w_sd->native_type,
                                                         (int) N, (int) g.n_ff));
    if (routed) {
    } else if (router_multi) {
        try {
            PdlScope ps(pdl);   // after the hc read's last kernel (the fork adds no node on this stream)
            if (sh_pair) {
                bf16_gemv_fp32_mmvf_pair(v_.mixed_, N, (const uint16_t*) w_router->data, v_.logits_, NE, NE,
                                         (const uint16_t*) w_gi->data, v_.sh_g_, 1, 1, N, n, cs);
                if (sh_fork) cudaEventRecord(v_.ev_rg_, cs);
            } else {
                bf16_gemv_fp32_mmvf_multi(v_.mixed_, N, (const uint16_t*) w_router->data, v_.logits_, NE, N,
                                          NE, n, cs);
            }
            if (has_gate_l)
                loop_lora_add(v_.mixed_, (int) N, v_.logits_, (int) NE, pass, l, LoopTarget::kMoeGate, n, cs);
            if (route_planned) {
                ResidentPlanArgs pa;
                pa.res = v_.hits_.d_res + l * g.n_expert; pa.n_expert = (int) g.n_expert;
                pa.cache_base = v_.hits_.cache_base; pa.slot_off = v_.slot_off_d_; pa.blob = (long long) v_.hits_.blob;
                pa.plan = v_.plan_; pa.capx = (long long) v_.max_t_ * K; pa.plan_err = v_.m_plan_err_;
                pa.tally = v_.tally_ != nullptr ? v_.tally_ + l * g.n_expert : nullptr;
                native_router_plan(v_.logits_, v_.ids_, v_.w_, n, (int) NE, (int) K, g.norm_topk, pa, cs);
            } else {
                native_router_multi(v_.logits_, v_.ids_, v_.w_, n, (int) NE, (int) K, cs, g.norm_topk);
            }
        } catch (const std::exception& e) { err = "verify router: " + std::string(e.what()); return false; }
    } else
    for (int t = 0; t < T; ++t) {
        MoEBuffers mb = ss.moe;
        mb.logits = v_.logits_ + t * NE; mb.ids = v_.ids_ + t * K; mb.weights = v_.w_ + t * K;
        if (!moe_route(wt, g, l, K, mb, v_.mixed_ + t * N, cs, err, nullptr)) return false;
    }
    if (dm && (v_.route_prior_ > 0.0f || v_.route_tail_skip_ > 0) && n * (int) K <= kDmCap) {   // opt-in routing changes
        ResidentTabs held;
        held.add(v_.dm_->res0 + l * g.n_expert);
        if (v_.dm_->pdev >= 0) held.add(v_.dm_->res1 + l * g.n_expert);
        for (const DecMoe::XPeer& x : v_.dm_->xp) held.add(x.res + l * g.n_expert);
        PdlScope pt(false);
        try {
            if (v_.route_prior_ > 0.0f && NE == 512 && K == 10)   // the selection again, biased toward the held experts
                route_prior_top10(v_.logits_, held, v_.route_prior_, v_.ids_, v_.w_, n, v_.dm_->route_counts, cs);
        } catch (const std::exception& e) { err = "verify route-prior: " + std::string(e.what()); return false; }
        if (v_.route_tail_skip_ > 0)   // then drop the tail experts no GPU holds
            route_tail_skip(v_.ids_, v_.w_, held, n * (int) K, (int) K, v_.route_tail_skip_, (int) g.n_expert,
                            v_.dm_->route_counts, cs);
    }
    if (dm) {   // the tiers, CUDA0's plan, the q8_1 rows and the rings in one launch
        DmRouteArgs ra;
        ra.ids = v_.ids_; ra.x = xm; ra.n_tok = n; ra.k = (int) K; ra.n_embd = (int) N;
        ra.n_expert = (int) g.n_expert; ra.layer = (int) l;
        ra.res0 = v_.dm_->res0 + l * g.n_expert;
        ra.res1 = v_.dm_->pdev >= 0 ? v_.dm_->res1 + l * g.n_expert : nullptr;
        ra.cache_base = v_.hits_.cache_base; ra.slot_off = v_.dm_->slot_off; ra.blob = (long long) v_.hits_.blob;
        ra.plan = v_.dm_->plan; ra.xq = v_.nat_xq_;
        const int64_t r = (int64_t) sidx;
        ra.ring_m = v_.dm_->m_ring + r; ra.x_m = v_.dm_->m_x + (size_t) r * v_.dm_->x_stride;
        ra.xq_m = v_.dm_->m_xq + (size_t) r * v_.dm_->xq_stride;
        ra.xh = v_.dm_->ptile;
        if (ra.xh) ra.xh_m = v_.dm_->m_xh + (size_t) r * v_.dm_->xh_stride;
        ra.host_seq_m = v_.m_seq_; ra.peer_seq_m = v_.dm_->m_w;
        ra.n_x = (int) v_.dm_->xp.size();
        for (int q = 0; q < ra.n_x; ++q) {
            const DecMoe::XPeer& x = v_.dm_->xp[(size_t) q];
            ra.xres[q] = x.res + l * g.n_expert;
            ra.xring_m[q] = x.m_ring + r;
            ra.xseq_m[q] = x.m_w;
        }
        ra.ring = (uint32_t) (r + 1); ra.ctr = v_.dm_->ctr;
        ra.stats = v_.dm_->wstat;
        ra.peer_cap = 0;
        ra.rows = v_.dm_->rq != nullptr || v_.dm_->warm != nullptr;
        PdlScope pr(false);   // after the router's kernel: a plain launch
        if (glue_on) {   // the ring's work inside post's gate/up launch, released by the read's counts
            glue_ring = ra;
            glue_ring.mode = 2; glue_ring.kinds = true;
            glue_ring.pub_ctr = v_.dm_->pub + 4 * r; glue_ring.pub_target = hc_fused_pub_arrivals();
            ring_fork = false;
        } else if (pk_ring) {   // the ring beside, CUDA0's plan and rows here
            cudaEventRecord(v_.ev_ring_, cs);
            cudaStreamWaitEvent(v_.ring_hi_, v_.ev_ring_, 0);
            DmRouteArgs rp = ra;
            rp.mode = 2; rp.xq_pub = v_.dm_->xq_pub; rp.kinds = glue_on;
            {
                PdlScope pp(false);
                dec_moe_route(rp, v_.ring_hi_);
            }
            cudaEventRecord(v_.ev_ring_join_, v_.ring_hi_);
            ra.mode = 1;
            if (v_.tile_type(l) != 0) ra.xq = nullptr;   // tile layers read mixed_ directly; skip unused q8_1 rows
        }
        if (!glue_on) dec_moe_route(ra, cs);
    } else if (route_planned) {
    } else if (v_.ar_on()) {
        resident_plan(v_.ids_, n * (int) K, (int) K, v_.hits_.d_res + l * g.n_expert, (int) g.n_expert,
                      v_.hits_.cache_base, v_.slot_off_d_, (long long) v_.hits_.blob,
                      v_.plan_, (long long) v_.max_t_ * K, nullptr, 0, cs,
                      v_.m_plan_err_, v_.tally_ != nullptr ? v_.tally_ + l * g.n_expert : nullptr);
    } else {
        if (v_.device_plan_)   // every routed expert resident: this group's plan without the host
            resident_plan(v_.ids_, n * (int) K, (int) K, v_.hits_.d_res + l * g.n_expert, (int) g.n_expert,
                          v_.hits_.cache_base, v_.slot_off_d_, (long long) v_.hits_.blob,
                          v_.plan_, (long long) v_.max_t_ * K, v_.skip_,
                          (uint32_t) (sidx + 1), cs);
        const int32_t* layer_res = v_.hits_.d_res != nullptr ? (v_.hits_.d_res + l * g.n_expert) : nullptr;
        doorbell_publish_res(xm, v_.ids_, layer_res, (int) g.n_expert, (int64_t) n * N, (int64_t) n * K,
                             v_.m_x_, v_.m_ids_, v_.m_seq_, cs);
    }
    stamp(l, 17);
    {
        const WeightRef *wgi = need(v, "ffn_gate_inp_shexp.weight", err), *wsg = need(v, "ffn_gate_shexp.weight", err),
                        *wsu = need(v, "ffn_up_shexp.weight", err), *wsd = need(v, "ffn_down_shexp.weight", err);
        if (!wgi || !wsg || !wsu || !wsd) return false;
        if (!native_of(wsg, v.name("ffn_gate_shexp.weight"), err) || !native_of(wsu, v.name("ffn_up_shexp.weight"), err) ||
            !native_of(wsd, v.name("ffn_down_shexp.weight"), err))
            return false;
        NativeSharedWeights nsw;
        nsw.gate_type = wsg->native_type; nsw.gate_data = wsg->native_data;
        nsw.up_type = wsu->native_type; nsw.up_data = wsu->native_data;
        nsw.down_type = wsd->native_type; nsw.down_data = wsd->native_data;
        nsw.q8_1 = sh_fork ? v_.sh_xq_ : v_.xq_;
        {
        try {
            PdlScope psh(false);   // the side chain's kernels follow each other
            if (sh_read)
                shared_expert_multi_rows(n, nsw, v_.sh_gate_, v_.sh_up_, v_.shared_, N, g.n_ff, sh_stream, v_.sh_hi2_,
                                         v_.ev_sh2_);
            else
                shared_expert_multi(n, xm, nsw, sh_pair ? nullptr : (const uint16_t*) wgi->data, v_.sh_gate_,
                                    v_.sh_up_, v_.sh_g_, v_.shared_, N, g.n_ff, sh_stream,
                                    sh_pair && sh_fork ? (void*) v_.ev_rg_ : nullptr,
                                    loop_on ? pass : -1, loop_on ? l : -1);
        } catch (const std::exception& e) {
            err = std::string("verify shared expert: ") + e.what();
            return false;
        }
        if (sh_fork) cudaEventRecord(v_.ev_join_[(size_t) (l - v_.lb_)], sh_stream);
        }
    }
    // dm: the route kernel wrote nat_xq_ (q8_1 rows); a float-row layer's grouped call and a tile layer's gate/up read
    // mixed_, which stays live until post
    if (dm || v_.tile_type(l) != 0) {}
    else if (basalt::kernels::cpu::expert_layout().native)
        native_expert_act_rows(basalt::kernels::cpu::expert_layout().fmt[(size_t) l], xm, n, v_.nat_xq_, cs);
    else
        quantize_q8_0_scaled(xm, v_.hit_xq_, v_.hit_xs_, (int64_t) n * N, cs);
    stamp(l, 18);
    stage(l, 18, xm, (int64_t) n * N);   // [pb7c-f] the expert activation rows (CPU ref gr_ffn_mixed)
    return true;
}

}  // namespace basalt::core

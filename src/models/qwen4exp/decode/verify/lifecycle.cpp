#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/kernels/mid_chain.hpp"   // prepare_device's mid_chain_init() (the sm_86 stub)
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/cpu/exl3_cpu.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/kernels/i8p_head.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

namespace basalt::core {
using namespace verify_detail;

// ---- the routed-expert counts of the zero-doorbell windows (Verifier::tally_), for the server's expert map
namespace {
struct TallyBuf {
    int device;
    uint32_t* d;
    int64_t n;
};
std::mutex g_tally_mu;
std::vector<TallyBuf> g_tally;
cudaStream_t g_tally_stream[16] = {};
uint32_t* g_tally_host = nullptr;
int64_t g_tally_host_n = 0;

void tally_add(int device, uint32_t* d, int64_t n) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    g_tally.push_back({device, d, n});
}
void tally_drop(uint32_t* d) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    g_tally.erase(std::remove_if(g_tally.begin(), g_tally.end(), [d](const TallyBuf& b) { return b.d == d; }), g_tally.end());
}
}  // namespace

bool route_tally_read(int64_t n, std::vector<uint32_t>& out) {
    std::lock_guard<std::mutex> lock(g_tally_mu);
    if (g_tally.empty() || n <= 0) return false;
    if (g_tally_host_n < n) {
        if (g_tally_host) cudaFreeHost(g_tally_host);
        g_tally_host = nullptr;
        g_tally_host_n = 0;
        if (cudaMallocHost((void**) &g_tally_host, (size_t) n * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            g_tally_host = nullptr;
            return false;
        }
        g_tally_host_n = n;
    }
    out.assign((size_t) n, 0u);
    bool any = false;
    for (const TallyBuf& b : g_tally) {
        if (b.n != n || b.device < 0 || b.device >= 16) continue;
        const OnDevice on_device(b.device);
        cudaStream_t& s = g_tally_stream[b.device];
        if (s == nullptr && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            s = nullptr;
            continue;
        }
        // a stream of its own: the copy runs beside a window in flight and reads its counts as they are
        if (cudaMemcpyAsync(g_tally_host, b.d, (size_t) n * sizeof(uint32_t), cudaMemcpyDeviceToHost, s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            cudaGetLastError();
            continue;
        }
        for (int64_t i = 0; i < n; ++i) out[(size_t) i] += g_tally_host[i];
        any = true;
    }
    return any;
}


Verifier::~Verifier() {
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    if (lz_s_) cudaStreamSynchronize(lz_s_);
    if (ple_s_) cudaStreamSynchronize(ple_s_);
    if (ple_s2_) cudaStreamSynchronize(ple_s2_);
    if (sh_cs_) cudaStreamSynchronize(sh_cs_);
    if (sh_hi_) cudaStreamSynchronize(sh_hi_);
    if (sh_hi2_) cudaStreamSynchronize(sh_hi2_);
    if (ring_hi_) cudaStreamSynchronize(ring_hi_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamSynchronize(q);
    dm_free();
    for (auto& e : exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : exec_nr_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& e : commit_exec_)
        if (e) cudaGraphExecDestroy(e);
    for (auto& kv : solo_sets_) {
        for (auto& e : kv.second.exec)
            if (e) cudaGraphExecDestroy(e);
        for (auto& e : kv.second.exec_nr)
            if (e) cudaGraphExecDestroy(e);
        for (auto& e : kv.second.commit)
            if (e) cudaGraphExecDestroy(e);
    }
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_gm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    if (arena_b_) cudaFree(arena_b_);
    if (logit_bias_device_) cudaFree(logit_bias_device_);
    if (row_bias_device_) cudaFree(row_bias_device_);
    if (row_mask_device_) cudaFree(row_mask_device_);
    if (lp_buf_) cudaFree(lp_buf_);
    if (h_commitb_) cudaFreeHost(h_commitb_);
    if (h_segb_) cudaFreeHost(h_segb_);
    if (h_segf_) cudaFreeHost(h_segf_);
    if (h_qseg_) cudaFreeHost(h_qseg_);
    if (cs_) cudaStreamDestroy(cs_);
    if (cm_) cudaStreamDestroy(cm_);
    if (ev_commit_go_) { cudaEventDestroy(ev_commit_go_); ev_commit_go_ = nullptr; }
    if (commit_ctl_) cudaFree(commit_ctl_);
    if (lz_s_) cudaStreamDestroy(lz_s_);
    if (lz_fork_) { cudaEventDestroy(lz_fork_); lz_fork_ = nullptr; }
    if (lz_join_) { cudaEventDestroy(lz_join_); lz_join_ = nullptr; }
    if (df_taps_ev_) { cudaEventDestroy(df_taps_ev_); df_taps_ev_ = nullptr; }
    if (sh_cs_) cudaStreamDestroy(sh_cs_);
    if (sh_hi_) cudaStreamDestroy(sh_hi_);
    if (sh_hi2_) cudaStreamDestroy(sh_hi2_);
    if (ev_sh2_) { cudaEventDestroy(ev_sh2_); ev_sh2_ = nullptr; }
    if (ring_hi_) cudaStreamDestroy(ring_hi_);
    if (ple_s_) cudaStreamDestroy(ple_s_);
    if (ple_s2_) cudaStreamDestroy(ple_s2_);
    if (ev_ple_fork_) cudaEventDestroy(ev_ple_fork_);
    if (ev_ple_join_) cudaEventDestroy(ev_ple_join_);
    if (ev_ple_val_) cudaEventDestroy(ev_ple_val_);
    for (cudaStream_t q : qs_)
        if (q) cudaStreamDestroy(q);
    for (cudaEvent_t& e : qev_) { if (e) cudaEventDestroy(e); e = nullptr; }
    if (ev_ring_) { cudaEventDestroy(ev_ring_); ev_ring_ = nullptr; }
    if (ev_ring_join_) { cudaEventDestroy(ev_ring_join_); ev_ring_join_ = nullptr; }
    if (commit_done_) { cudaEventDestroy(commit_done_); commit_done_ = nullptr; }
    // the step-9 v112: the dangling-handle reset -- the ONLY cudaEventQuery site without a
    // same-call null guard is execution.cpp:481 ('commit_pending_ && cudaEventQuery(
    // commit_done_)'): ~Verifier (:37) synchronizes cm_/lz_s_ WITHOUT draining the commit
    // (commit_pending_ stays true unless wait_commit :330 ran first), :102 then destroys
    // the handle leaving it non-null, and a later wait_commit (:95) or run_end (:481)
    // queries the FREED handle -> cudaErrorInvalidValue. This is the memcheck killer:
    // today's v110 run died at the 5th such hit (16:51, BENCH-MEMCHECK-EXIT=1, pre-load,
    // 'Program hit cudaErrorInvalidValue ... cudaEventQuery') -- and a dead handle on
    // :95's cudaStreamWaitEvent silently drops the commit ordering edge, the #1 IMA
    // suspect for the mtp-prefill tail (class 3, GLM round-6 §4 link).
    commit_pending_ = false;   // the pending flag must die with the handle (wait_commit
                               // :330 already clears before sync; the dtor path did not)
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_rg_) { cudaEventDestroy(ev_rg_); ev_rg_ = nullptr; }
    for (cudaEvent_t& e : ev_join_) { if (e) cudaEventDestroy(e); e = nullptr; }   // the step-9 4-hardening + v124 null
    if (ev_opt_) { cudaEventDestroy(ev_opt_); ev_opt_ = nullptr; }
    if (fence_ev_) { cudaEventDestroy(fence_ev_); fence_ev_ = nullptr; }
    if (prof_) cudaFree(prof_);
    if (oracle_dev_) cudaFree(oracle_dev_);   // [pb7c-o] after the captured graphs are gone (destruction order: this runs in ~Verifier)
    if (oracle_ready_d_) cudaFree(oracle_ready_d_);
    if (oracle_tok_dev_) cudaFree(oracle_tok_dev_);
    if (mix_witness_) cudaFree(mix_witness_);   // [pb7c-mix]
    if (mix_ready_d_) cudaFree(mix_ready_d_);
    if (link_st_) cudaFree(link_st_);
    if (skip_) cudaFree(skip_);
    if (slot_off_d_) cudaFree(slot_off_d_);
    if (tally_) {
        tally_drop(tally_);
        cudaFree(tally_);
    }
    if (arena_) cudaFree(arena_);
    void* hosts[] = {h_tok_, h_cd_omega_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_seq_, h_flag_, h_ymiss_, h_pend_,
                     h_flagA_, h_plan_, h_flagB_, h_q_, h_qp_, h_top_, h_head_from_, h_plan_err_, h_pprev_};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
}

void Verifier::give_back() {
    const OnDevice on_device(device_);
    if (cs_) cudaStreamSynchronize(cs_);
    if (cm_) cudaStreamSynchronize(cm_);
    for (auto& e : exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : exec_nr_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& e : commit_exec_)
        if (e) { cudaGraphExecDestroy(e); e = nullptr; }
    for (auto& kv : exec_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    for (auto& kv : commit_bm_)
        if (kv.second) cudaGraphExecDestroy(kv.second);
    exec_bm_.clear();
    commit_bm_.clear();
    bm_used_.clear();
    if (arena_b_) { cudaFree(arena_b_); arena_b_ = nullptr; }
    if (arena_) { cudaFree(arena_); arena_ = nullptr; }
}

void Verifier::size_window(int64_t n_vocab, const ModelGeometry& g, int64_t max_cells, int64_t k, int max_t) {
    n_vocab_ = n_vocab;
    const basalt::kernels::QsaShapes s = shapes_of(g);
    cap_ = basalt::kernels::qsa_selection_width(basalt::kernels::kTopkMaxCells, s);
    max_blocks_ = max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) basalt::kernels::qsa_decode_attn_scratch_floats(cap_, s);
    // the GPU plan's words: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    const int64_t cap = (int64_t) max_t * k;
    plan_i32_ = ((4 + (cap + 1) + cap + cap + 1) & ~1ll) + 4 * cap + (cap + 1) + 1;
}

uint64_t Verifier::carve(uint8_t* base, const ModelGeometry& g, int64_t k, int max_t) {
    const basalt::kernels::QsaShapes s = shapes_of(g);
    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) (g.n_gdn_layers() + basalt::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t nQ = (uint64_t) (g.n_qsa_layers() + basalt::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t HS = (uint64_t) basalt::kernels::NG_HIST * basalt::kernels::ple_hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD),
                                                g.dense() ? (uint64_t) g.n_ff : 0);   // a dense feed-forward's down projection reads its width
    Bump b;
    b.base = base;
    tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * basalt::kernels::kStepCount);
    pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T + nG);
    ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
    if (basalt::kernels::loop_adapter().loaded()) {
        R_anchor_ = b.take<float>(T * HC * N);
        R_mprev_ = b.take<float>(T * HC * N);
        R_m0_ = b.take<float>(T * HC * N);
        ab_alpha_ = b.take<float>(T * HV);
        ab_beta_ = b.take<float>(T * HV);
    }
    mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
    inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
    lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
    xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
    sh_xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
    qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
    gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
    z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV); gab_ = b.take<float>(2 * T * HV);
    qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
    kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
    idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
    scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
    attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
    attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
    tail_snap_ = b.take<float>(nQ * TS);
    logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
    shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
    hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
    plan_ = b.take<int32_t>((uint64_t) plan_i32_ + 16);
    staging_ = b.take<uint8_t>((uint64_t) kStagingHost * basalt::kernels::cpu::expert_layout().max_blob);
    hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
    uint64_t nat_act = (N / 32) * 36, nat_scratch = basalt::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff);
    for (const auto& f : basalt::kernels::cpu::expert_layout().fmt) {   // the EXL3 types need more of both
        nat_act = std::max<uint64_t>(nat_act, basalt::kernels::native_expert_act_bytes(f));
        nat_scratch = std::max<uint64_t>(nat_scratch, basalt::kernels::native_expert_scratch_bytes(
            basalt::kernels::native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff), (int64_t) (T * K)));
    }
    nat_xq_ = b.take<uint8_t>(T * nat_act);
    xh16_ = b.take<uint16_t>(T * N);
    hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
        basalt::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff), nat_scratch));
    head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
    sh_gate_ = b.take<float>(T * (uint64_t) g.ffn_width());
    sh_up_ = b.take<float>(T * (uint64_t) g.ffn_width()); sh_g_ = b.take<float>(T + 4);
    head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
    if (head_on_ && head_form_.vproxy_bytes > 0) {
        vhead_scratch_ = b.take<uint8_t>(basalt::kernels::q6k_vhead_scratch_bytes());
        head_from_d_ = b.take<int32_t>(4);
    }
    if (head_on_ && head_form_.screened()) {
        vhead_scratch_ = b.take<uint8_t>(head_form_.i8 ? basalt::kernels::i8p_vhead_scratch_bytes()
                                                                   : basalt::kernels::q80p_vhead_scratch_bytes());
        head_keep_d_ = b.take<int32_t>(1);
    }
    hist_snap_ = b.take<float>(T * HS);
    ple_win_ = b.take<float>(2 * T * HC * N);
    ple_key_ = b.take<float>(T * HC * N); ple_val_ = b.take<float>(T * N);
    ple_q8_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N, (int) T));
    {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        bool need_v8 = false;
        for (int64_t l = 0; lay.native && l < lay.n_layers; ++l) {
            if (lay.has_per_expert(l) && basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0))) {
                need_v8 = true;
                break;
            }
        }
        if (need_v8)
            v8_descs_ = b.take<basalt::kernels::Exl3ExpertDesc>((uint64_t) g.n_layers * (uint64_t) g.n_expert);
    }
    return b.used;
}

int Verifier::plan_rows(const ModelGeometry& g, int64_t k, int max_t) {
    if (!g.dense() && k > 0 && (int64_t) max_t * k > basalt::kernels::kResidentPlanEntries)
        return std::max(2, basalt::kernels::kResidentPlanEntries / (int) k);
    return max_t;
}

uint64_t Verifier::arena_bytes(const ModelGeometry& g, const NativeHead::Form* head, int64_t n_vocab, int64_t k,
                               int64_t max_cells, int max_t) {
    max_t = plan_rows(g, k, max_t);
    Verifier v;
    v.head_on_ = head != nullptr;
    if (head != nullptr) v.head_form_ = *head;
    v.size_window(n_vocab, g, max_cells, k, max_t);
    return v.carve(nullptr, g, k, max_t);
}

void Verifier::prepare_device() {
    basalt::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
    basalt::kernels::hc_fused_init();
    basalt::kernels::wait_abort_init();
    basalt::kernels::mid_chain_init();
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    cudaGetDevice(&device_);   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    if (!basalt::kernels::wait_abort_try_init()) { err = "verify: no device wait-abort word"; return false; }
    prepare_device();   // Adamant: the static prepare_device() (fused_gr_check/hc_fused_init/wait_abort_init)
                        // additionally calls mid_chain_init(); mid_chain.cu stays excluded on this port
                        // (qwen4exp.cmake), so its init symbol is stubbed -- see the mid_chain note there
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    home_ss_ = &ss;
    hits_ = hits;
    head_ = head;
    head_on_ = head != nullptr;
    head_form_ = head != nullptr ? head->form() : NativeHead::Form{};
    max_t = plan_rows(g, ss.k, max_t);
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > basalt::kernels::kVerifyMaxT) {
        err = "verify: the window must hold 2.." + std::to_string(basalt::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (!g.dense() && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (the model file's profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv nvfp4, a smaller draft vocabulary, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!basalt::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.n_expert_used || g.ssm_state_size != 128 ||
        g.ssm_d_conv != 4) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    size_window(wo->ne1, g, ss.qsa_states[ss.qsa_primary()].max_cells, ss.k, max_t);

    const basalt::kernels::QsaShapes s = shapes_of(g);
    cap_ = basalt::kernels::qsa_selection_width(basalt::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = (int64_t) basalt::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) (g.n_gdn_layers() + basalt::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t nQ = (uint64_t) (g.n_qsa_layers() + basalt::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval));
    const uint64_t HS = (uint64_t) basalt::kernels::NG_HIST * basalt::kernels::ple_hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    const int max_in = (int) std::max<uint64_t>(std::max<uint64_t>(N, ZV), NH * HD);

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * basalt::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((3 + T + nG) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(64, (void**) &h_pend_, (void**) &m_pend_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 16, (void**) &h_q_, (void**) &m_q_) &&
              mapped(T * 4 + 16, (void**) &h_qp_, (void**) &m_qp_) &&
              mapped(T * kTopIds * 4 + 16, (void**) &h_top_, (void**) &m_top_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_head_from_, (void**) &m_head_from_) &&
              mapped(64, (void**) &h_pprev_, (void**) &m_pprev_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_) &&
              // the loop CD omega vector: mapped LAST so an unloaded start keeps the stock mapping order
              // (every m_* device offset byte-identical to stock = the N2 unloaded invariance); the loaded
              // start reads it through h_cd_omega_ only when the adapter is live.
              mapped(T * 4 + 16, (void**) &h_cd_omega_, (void**) &m_cd_omega_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        if (!mapped((size_t) plan_i32_ * 4 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.staged = &Verifier::raise_flag_b;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    const uint64_t arena_b = carve(nullptr, g, ss.k, max_t);
    arena_held_ = arena_b;
    if (cudaMalloc(&arena_, arena_b) != cudaSuccess) {
        err = "verify: the device arena (" + std::to_string(arena_b >> 20) + " MiB) does not fit";
        return false;
    }
    cudaMemset(arena_, 0, arena_b);
    {   // two stamps a layer around the staged copies of a batch window (read between windows to measure the link under load)
        const size_t nst = (size_t) g.n_layers * 2;
        if (cudaMalloc((void**) &link_st_, nst * 8) != cudaSuccess) { link_st_ = nullptr; (void) cudaGetLastError(); }
        else cudaMemset(link_st_, 0, nst * 8);
    }
    prof_on_ = diagnostics().profile;
    if (prof_on_) decode_gaps().host_on = true;
    if (next_ == nullptr && exp_flag("host_ev", 0) != 0) decode_events().enable(4000);
    if (prof_on_) {
        // [pb7c-f] the stage-value fingerprint (ADAMANT_PB7_STAGE) rides a second region after the
        // stamps: n_layers * 32 words at offset n_layers * kProfPer + 8.
        const size_t np = (size_t) g.n_layers * kProfPer + 8 + (size_t) g.n_layers * 32;
        // PB7 diagnostic (ADAMANT_PB7_MAP=1 + --profile 1): the stamps ride a host-MAPPED word instead of
        // device memory -- an async fault kills the device queue, so the after-sync device read never
        // happens; the mapped word still holds the LAST stamp the GPU published before the fault.
        if (getenv("ADAMANT_PB7_MAP") != nullptr) {
            if (cudaHostAlloc((void**) &prof_, np * 8, cudaHostAllocMapped) == cudaSuccess) {
                memset(prof_, 0, np * 8);
                prof_h_.assign(np, 0);
                basalt::log::warn("basalt pb7", "stage stamps on a host-mapped word (%zu entries)", np);
            } else { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        } else if (cudaMalloc((void**) &prof_, np * 8) != cudaSuccess) { prof_on_ = false; prof_ = nullptr; cudaGetLastError(); }
        else { cudaMemset(prof_, 0, np * 8); prof_h_.assign(np, 0); }
        // [pb7c-t] the trace scratch: 17 tag slots x (head, sum), read back after the window sync
        if (prof_ != nullptr && cudaMalloc((void**) &tok_scr_, 17 * 2 * sizeof(float)) != cudaSuccess) {
            tok_scr_ = nullptr;
            cudaGetLastError();
        }
        // [pb7c-o] the oracle storage: R 8192 + (fused|oracle) x (rs 4 + lo 256 + inj 4 +
        // mixed 2048) 2*2312 floats + 3 * 2304 B Q8_1 (fused xq, oracle xq, requant fused)
        if (getenv("ADAMANT_PB7_ORACLE") != nullptr &&
            cudaMalloc((void**) &oracle_dev_, (8192 + 2 * 2312) * sizeof(float) + 3 * 2304) == cudaSuccess &&
            cudaMalloc((void**) &oracle_ready_d_, sizeof(uint32_t)) == cudaSuccess &&
            cudaMalloc((void**) &oracle_tok_dev_, sizeof(int32_t)) == cudaSuccess) {
            cudaMemset(oracle_dev_, 0, (8192 + 2 * 2312) * sizeof(float) + 3 * 2304);
            cudaMemset(oracle_ready_d_, 0, sizeof(uint32_t));
        } else {
            oracle_dev_ = nullptr;   // [pb7c-o] any failure disables the whole diagnostic
            cudaGetLastError();
        }
        // [pb7c-mix fix] independent gate: an ADAMANT_PB7_MIX-only run must not be starved by
        // the ORACLE block's cudaMalloc chain (mix_witness_ stayed nullptr => zero log lines).
        if (getenv("ADAMANT_PB7_MIX") != nullptr &&
            cudaMalloc((void**) &mix_witness_, sizeof(kernels::HcMixWitness)) == cudaSuccess &&
            cudaMalloc((void**) &mix_ready_d_, sizeof(uint32_t)) == cudaSuccess) {
            cudaMemset(mix_witness_, 0, sizeof(kernels::HcMixWitness));
            cudaMemset(mix_ready_d_, 0, sizeof(uint32_t));
        } else {
            mix_witness_ = nullptr;
            cudaGetLastError();
        }
    }
    carve((uint8_t*) arena_, g, ss.k, max_t);
    if (v8_descs_ != nullptr) {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        std::vector<basalt::kernels::Exl3ExpertDesc> hd((size_t) g.n_layers * (size_t) g.n_expert);
        for (int64_t l = 0; lay.native && l < g.n_layers && l < lay.n_layers; ++l) {
            if (!lay.has_per_expert(l) || !basalt::kernels::cpu::stq_pair_supported(lay.gu_type(l, 0))) continue;
            const auto& f = lay.fmt[(size_t) l];
            for (int64_t e = 0; e < g.n_expert; ++e) {
                hd[(size_t) l * (size_t) g.n_expert + (size_t) e] =
                    basalt::kernels::exl3_expert_desc_pair1(lay.gu_type(l, e), lay.d_type(l, e), f.n_embd, f.n_ff);
            }
        }
        if (cudaMemcpy(v8_descs_, hd.data(), hd.size() * sizeof(basalt::kernels::Exl3ExpertDesc),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "verify: v8 STQ expert descriptor upload failed";
            return false;
        }
    }
    sink_.staging_cap = kStagingHost;
    int cs_least = 0, cs_greatest = 0;
    cudaDeviceGetStreamPriorityRange(&cs_least, &cs_greatest);
    const int cs_prio = main_high_ ? cs_greatest : 0;
    if (cudaStreamCreateWithPriority(&cs_, cudaStreamNonBlocking, cs_prio) != cudaSuccess ||
        // the step-9 v57: the shared-expert chain's low-priority lane is the last untested
        // scheduler suspect for the starved ev_join_[32] fork (the L1 matrix shows join[32]
        // recorded but the chain's upstream edges never completing while sh2=r): give
        // sh_cs_ the GREATEST priority so its kernels cannot queue behind the main cs_
        // tail's low-priority side branches (lz_s_/ring_hi_ run at -5)
        // the step-9 v58: sh_cs_ creation GUARDED off (stays nullptr) so every shared-chain
        // selector ('sh_cs_ ? sh_cs_ : sh_hi_' at the sh_fork sites in record_layer/
        // record_gdn) lands on the HIGH-priority sh_hi_ lane -- v57's greatest-priority
        // sh_cs_ (12:18) still wedged, and the L1 matrix's fork=-/rg=- names the pre-fork
        // cs_ edge as the never-completing one; :49/:88's null checks tolerate the nullptr
        (cudaStreamCreateWithPriority(&sh_cs_, cudaStreamNonBlocking, cs_greatest), false)) {
        err = "verify: stream create failed";
        return false;
    }
    if (true) {   // v58: force the sh_hi_ lane (the create result above is discarded)
        if (sh_cs_ != nullptr) { cudaStreamDestroy(sh_cs_); sh_cs_ = nullptr; }
    }
    {
        int least = 0, greatest = 0;
        if (cudaDeviceGetStreamPriorityRange(&least, &greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaStreamCreateWithPriority(&sh_hi2_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_sh2_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithPriority(&ring_hi_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ring_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&ple_s2_, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_fork_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_join_, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_ple_val_, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: side stream create failed";
            return false;
        }
        basalt::log::info("basalt verify", "side branches at stream priority %d", greatest);
    }
    if (cudaStreamCreateWithFlags(&cm_, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_commit_go_, cudaEventDisableTiming) != cudaSuccess ||
        cudaMalloc((void**) &commit_ctl_, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess ||
        cudaMemset(commit_ctl_, 0, sizeof(basalt::kernels::CommitCtl)) != cudaSuccess) {
        err = "verify: commit stream create failed";
        return false;
    }
    {
        int sms = 0;
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device_ >= 0 ? device_ : 0);
        fin_blocks_ = sms;
        gdn_in_place_ = basalt::core::exp_flag("gdn_in_place", 1) != 0;
    }
    if (!basalt::kernels::gdn_commit_lazy_none(commit_ctl_) ||
        // the step-9 v93: the lazy commit's side stream at the GREATEST priority --
        // v90's 14:44 run named the release path end-to-end (53=entry, 54=wait_abort_release
        // ran, 55=cs_ NOT ready): the host's UINT32_MAX words land, yet the captured
        // commit(33) node on the cs_prio (lowest-class) lz_s_ never gets scheduled to
        // re-poll cseen while the saturated cs_ chain owns the SMs; the v57/v58/v61/v62
        // priority arms all moved cs_/sh_cs_/main, never lz_s_ itself
        cudaStreamCreateWithPriority(&lz_s_, cudaStreamNonBlocking, cs_greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&lz_join_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: lazy commit stream create failed";
        return false;
    }
    *(volatile uint32_t*) h_pend_ = 0;
    if (cudaEventCreateWithFlags(&commit_done_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&ev_rg_, cudaEventDisableTiming) != cudaSuccess) {
        err = "verify: event create failed";
        return false;
    }
    ev_join_.assign((size_t) (le_ - lb_ + 1), nullptr);   // the step-9 4-hardening: per-layer join events
    for (cudaEvent_t& e : ev_join_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "verify: event create failed";
            return false;
        }
    {
        int least = 0, greatest = 0;
        bool qok = cudaDeviceGetStreamPriorityRange(&least, &greatest) == cudaSuccess;
        for (auto& q : qs_) qok = qok && cudaStreamCreateWithPriority(&q, cudaStreamNonBlocking, greatest) == cudaSuccess;
        for (auto& e : qev_) qok = qok && cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess;
        if (!qok) { err = "verify: QSA branch stream create failed"; return false; }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            ar_forced_ = diagnostics().zero_doorbell;
            all_resident_ = all_ok || ar_forced_;
        }
    }
    device_plan_ = false;
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = cudaMalloc((void**) &skip_, 64) == cudaSuccess && cudaMemset(skip_, 0, 64) == cudaSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = cudaMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == cudaSuccess &&
                  basalt::core::device_copy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             cudaMemcpyHostToDevice) == cudaSuccess;
        }
        if (!ok2) { cudaGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    // the expert map's routed counts: the zero-doorbell graph plans on the device, so its plan kernels count them
    // (a few atomics a layer in a kernel that runs anyway); without the buffer they count nothing
    if (all_resident_ && tally_ == nullptr && g.n_layers > 0 && g.n_expert > 0) {
        const size_t tb = (size_t) g.n_layers * (size_t) g.n_expert * sizeof(uint32_t);
        if (cudaMalloc((void**) &tally_, tb) == cudaSuccess && cudaMemset(tally_, 0, tb) == cudaSuccess) {
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
            tally_add(dev, tally_, g.n_layers * g.n_expert);
        } else {
            cudaGetLastError();
            if (tally_) cudaFree(tally_);
            tally_ = nullptr;
        }
    }
    if (!dm_init(err)) return false;
    basalt::log::info("basalt verify", "window up to %d tokens, %.1f MiB of device buffers%s", max_t,
                 (double) arena_b / 1048576.0,
                 all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

}  // namespace basalt::core

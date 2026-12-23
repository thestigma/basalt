#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "common.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"   // [pb7c-o] hc8_gr_read_multi
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"   // [pb7c-o] hc_fp8_mix_has
#include "basalt/kernels/wait_abort.hpp"   // [pb7c-o] wait_abort_device_word/wait_abort_code
#include "basalt/kernels/native_mmvq.hpp"   // [pb7c-o] native_quantize_q8_1
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace basalt::core {
using namespace verify_detail;

// PB7 diagnostic gate (ADAMANT_PB7_TRACE=1): the verify window's identity at launch and at the end
// (T/pos0 + the graph mode + both stream syncs' returns kept apart).
bool pb7_launch_trace() {
    static const bool on = getenv("ADAMANT_PB7_TRACE") != nullptr;
    return on;
}

// The LAST kernel/launch site the calling thread recorded or launched (capture runs on the request
// thread, so this names the final recording step before cudaGraphLaunch; the prefill/commit launches
// move the same word, so a stale name still brackets the phase that ended the window's recording).
const char* volatile g_pb7_last_launch = nullptr;
void pb7_note_launch(const char* what) {
    if (pb7_launch_trace()) g_pb7_last_launch = what;
}

void Verifier::stage_inputs(int T, const int32_t* tokens, int64_t pos0) {
    using namespace basalt::kernels;
    const ModelGeometry& g = *g_;
    const QsaShapes s = shapes_of(g);
    int32_t* const pk = h_pos_ + (size_t) max_t_ * g.n_head;
    int32_t* const pi = pk + (size_t) max_t_ * g.n_head_kv;
    for (int t = 0; t < T; ++t) {
        h_tok_[t] = tokens[t];
        qsa_step_fill(h_step_ + t * kStepCount, pos0 + t, s);
        const int32_t rope_pos = (int32_t) (pos0 + t) + solo_rope_off_;
        for (int64_t h = 0; h < g.n_head; ++h) h_pos_[t * g.n_head + h] = rope_pos;
        for (int64_t h = 0; h < g.n_head_kv; ++h) pk[t * g.n_head_kv + h] = rope_pos;
        for (int64_t h = 0; h < g.idx_q_heads; ++h) pi[t * g.idx_q_heads + h] = rope_pos;
    }
    const LoopAdapter& la = loop_adapter();
    if (la.cd_active() && h_cd_omega_ != nullptr) {
        if (pos0 == 0) {
            cd_gen_pos0_ = 0;
            cd_think_end_pos_ = -1;
        } else if (cd_gen_pos0_ < 0) {
            cd_gen_pos0_ = pos0;
        }
        if (cd_think_end_pos_ >= 0 && pos0 <= cd_think_end_pos_) cd_think_end_pos_ = -1;
        if (head_sampling_ && la.think_end_id >= 0 && cd_think_end_pos_ < 0) {
            for (int t = 0; t < T; ++t) {
                if (pos0 + t >= cd_gen_pos0_ && tokens[t] == la.think_end_id) {
                    cd_think_end_pos_ = pos0 + t;
                    break;
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            const int64_t p = pos0 + t;
            const int64_t gen = (p > cd_gen_pos0_) ? (p - cd_gen_pos0_) : 0;
            const bool after_think = head_sampling_ && cd_think_end_pos_ >= 0 && p >= cd_think_end_pos_;
            h_cd_omega_[t] = la.effective_cd_omega(gen, after_think);
        }
    }
    *(volatile uint32_t*) h_seq_ = 0;
    *(volatile uint32_t*) h_flag_ = 0;
    *(volatile uint32_t*) (h_flag_ + 8) = 0;
    *(volatile uint32_t*) h_flagA_ = 0;
    *(volatile uint32_t*) h_flagB_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    last_t_ = T;
    last_pos0_ = pos0;
    for (int t = 0; t < T; ++t) last_tokens_[t] = tokens[t];
    staged_ = true;
}

// One window through every stage: all of them launch first (a later stage's graph waits on the hand-off flag its
// predecessor's graph raises), then the host serves each stage's rings in turn.  Stages that share a card (a split's
// reference with both on CUDA0, --diag-gpu-same) launch each once the one before has ended: a later stage's wait for
// the hand-off would hold the card its predecessor's layers need, and the window would never reach its first ring.
bool Verifier::run(int T, const int32_t* tokens, int64_t pos0, PoolMultiFn pool, void* user, int32_t* out,
                   std::string& err) {
    const std::function<void()> served = std::move(served_hook_);
    served_hook_ = nullptr;
    bool one_card = false;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (v->lb_ > 0 && v->h_flag_ != nullptr) *(volatile uint32_t*) (v->h_flag_ + 12) = 0;
        one_card = one_card || (v->next_ != nullptr && v->next_->device_ == device_);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    auto release_from = [](Verifier* first, Verifier* stop) {
        for (Verifier* s = first; s != stop; s = s->next_) {
            s->release_gpu_waits(5000);
            (void) s->peer_released();
        }
    };
    for (Verifier* v = this; v != nullptr && !one_card; v = v->next_)
        if (!v->run_begin(T, tokens, pos0, err)) {
            release_from(this, v);
            return false;
        }
    void* u = user;
    for (Verifier* v = this; v != nullptr; v = v->next_) {
        if (one_card && !v->run_begin(T, tokens, pos0, err)) return false;
        if (!v->run_serve(pool, u, err)) {
            release_from(v, one_card ? v->next_ : nullptr);
            return false;
        }
        if (v->next_ == nullptr && served) served();
        if (v->next_ == nullptr && !v->commit_early(err)) return false;
        if (!v->run_end(v->next_ == nullptr ? out : nullptr, err)) {
            release_from(v->next_, one_card ? v->next_ : nullptr);
            return false;
        }
        u = v->next_user_;
    }
    return true;
}

// The window's staging and launch, and the flags that need no host service.
bool Verifier::run_begin(int T, const int32_t* tokens, int64_t pos0, std::string& err, cudaEvent_t after) {
    using namespace basalt::kernels;
    if (!commit_flush(err)) return false;
    if (early_) { err = "verify: commit_early committed a window the session never kept"; return false; }
    const OnDevice on_device(device_);
    last_batch_ = false;
    if (T < 1 || T > solo_max_t()) { err = "verify: window size out of range"; return false; }
    if (released_.load()) { err = "verify: an earlier window never finished on the GPU; restart the engine"; return false; }
    if (wait_abort_code() != 0) { err = "verify: a device wait timed out in an earlier window; restart the engine"; return false; }
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    if (pos0 + T > ss.qsa_states[ss.qsa_primary()].max_cells) { err = "verify: the window runs past the context"; return false; }
    if (!refresh_ar(err) || !capture(T, err) || !capture_commit(err)) return false;
    DecodeGaps& gm = decode_gaps();
    gm.mark(11);
    const Clock::time_point t0 = Clock::now();
    decode_events().record(DecodeEvents::kRunEntry, cs_, 1);
    if (!staged_) stage_inputs(T, tokens, pos0);
    staged_ = false;
    const bool ple_on = ss.ple.ready() && ple_stage();
    static const bool ple_check = basalt::core::exp_flag("ple_dev", 0) == 2;   // both gathers, compared at the end
    const bool do_ple = ple_on && (ple_dev_ == nullptr || ple_check);   // the host's gather
    if (ple_on && ple_dev_ != nullptr) {
        h_pprev_[0] = ss.ple_prev[0];
        h_pprev_[1] = ss.ple_prev[1];
    }
    fl_.ple_rows.resize((size_t) kVerifyMaxT * PLE_N_HEADS);
    uint32_t* const ple_rows = fl_.ple_rows.data();
    if (do_ple) {
        int32_t prev[2] = {ss.ple_prev[0], ss.ple_prev[1]};
        for (int t = 0; t < T; ++t) {
            ngram_rows(&tokens[t], prev, 1, ss.ple.consts, ple_rows + t * PLE_N_HEADS);
            prev[0] = prev[1];
            prev[1] = tokens[t];
        }
        ss.ple.table->prefetch_batch(ple_rows, (size_t) T);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    gm.mark(12);
    const bool tail = tail_on();   // the graph launched below runs the device-planned tail
    gs_split_ = tail && gs_mixl_ != nullptr;
    if (gs_split_ && !gs_live_ && !gs_move(true, err)) return false;
    if (tail) {   // this window's residency, then the peer window ahead of CUDA0's
        if (!dm_begin(err, &gm)) return false;
    }
    ms_host += ms_since(t0);
    if (prof_on_) decode_gaps().verify_end = 0;   // set again only by a collected window
    const Clock::time_point tl = Clock::now();
    DecodeEvents& dev = decode_events();
    dev.stamp(5);
    if (next_ == nullptr && dev.on) { dev.next_window(); dev.record(DecodeEvents::kVerifyPre, cs_); }
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    // an async commit still running: the window's first node waits for it once the commit's begin kernel has run (the
    // device then knows the epoch); if that does not happen within moments, the window follows the commit on the device
    if (!finisher_on() || (commit_pending_ && !commit_begun()))
        order_after_commit(true);
    if (after != nullptr) cudaStreamWaitEvent(cs_, after, 0);   // behind another verifier's work on the same state
    if (wait_ev_ != nullptr) {
        cudaStreamWaitEvent(cs_, wait_ev_, 0);
        wait_ev_ = nullptr;
    }
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? std::clamp(head_from_, 0, T) : T;
    head_from_ = 0;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    set_head_keep(head_keep());
    if (!hs_launch(T, err)) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        return false;
    }
    if (oracle_ready_d_ != nullptr) cudaMemsetAsync(oracle_ready_d_, 0, sizeof(uint32_t), cs_);   // [pb7c-o fix B] the executed graph must re-publish 1
    if (mix_ready_d_ != nullptr) cudaMemsetAsync(mix_ready_d_, 0, sizeof(uint32_t), cs_);          // [pb7c-mix fix] same pattern
    const cudaError_t le = cudaGraphLaunch(ar_off_ ? exec_nr_[T] : exec_[T], cs_);
    if (pb7_launch_trace()) {
        basalt::log::warn("basalt pb7", "launch T %d pos %lld ar %d in_place %d commit_pend %d lazy %d last_rec %s: graph %s",
                          T, (long long) pos0, (int) ar_on(), in_place_run_, (int) commit_pending_, (int) lazy_on(),
                          g_pb7_last_launch ? g_pb7_last_launch : "-", cudaGetErrorString(le));
        if (prof_on_ && prof_ != nullptr)   // the mapped word's last stamp BEFORE this replay (previous window)
            basalt::log::warn("basalt pb7", "pre-replay last stamp %llu", prof_[0]);
    }
    in_place_run_ = T == 1 ? (ar_off_ ? 1 : 0) : -1;
    if (next_ == nullptr) dev.record(DecodeEvents::kVerifyPost, cs_);
    ms_launch += ms_since(tl);
    if (le != cudaSuccess) {
        if (tail) { release_gpu_waits(5000); (void) peer_released(); }
        err = std::string("verify: launch: ") + cudaGetErrorString(le);
        return false;
    }
    lz_pending_ = false;   // the window applies the lazy layers (lazy_on) before their GDN kernels
    lz_forked_ = false;   // the step-9 v47: fresh window; the :216 observation sets it live
    // a sampled or penalized request's head sampling queued behind the window now, not after a sync
    const float phase_t = phase_.active() ? phase_.think_temperature : sampling_.temperature;
    const bool sampled = phase_t > 0.0f && (!sampling_.greedy || phase_.active());
    const bool biased = sampling_.logit_bias != nullptr;
    const bool early_sample = le_ >= g.n_layers && head_sampling_ && (sampled || hist_d_ != nullptr || biased);
    // the draft probe: row t asks for the probability of the window's token t + 1
    const bool probe = draft_probe_ && head_sampling_ && sampled && T > 1 && le_ >= g.n_layers;
    // the sampled rows' kept lists; the wide path keeps none
    top_valid_ = head_sampling_ && sampled && le_ >= g.n_layers &&
                 sampler_list_len(sampling_.top_k, (int) n_vocab_) <= kSamplerNarrowMax;
    if (probe)
        for (int t = 0; t + 1 < T; ++t) h_q_[t] = tokens[t + 1];
    if (early_sample) {
        SamplerParams sp = sampling_;
        if (phase_.active()) { sp.temperature = phase_.think_temperature; sp.greedy = false; }
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
    }
    (void) cudaStreamQuery(cs_);
    if (taps_hook_) {
        const std::function<void()> f = std::move(taps_hook_);
        taps_hook_ = nullptr;
        if (df_taps_event() != nullptr) f();   // (set before refresh_ar chose the graph: this one may record no event)
    }
    if (auto f = take_post_launch()) f();
    gm.mark(15);
    fl_.T = T;
    fl_.pos0 = pos0;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = do_ple;
    fl_.sampled = sampled;
    fl_.biased = biased;
    fl_.early_sample = early_sample;
    fl_.probe = probe;
    if (ar_on()) {
        if (do_ple) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return false;
            }
            ms_host += ms_since(tp);
        }
        ar_handoff();
    } else {
    // the side branch of layer 1's PLE projections (and a stage starting at layer 1) waits for the rows alone
    const bool ple_early = (ple_side_[ar_off_ ? 1 : 0] || lb_ == 1) && do_ple;
    if (ple_early) {
        const Clock::time_point tp = Clock::now();
        if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
            release_gpu_waits(5000);
            (void) peer_released();
            return false;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        *(volatile uint32_t*) (h_flag_ + 8) = 1;
        ms_host += ms_since(tp);
    }
    fl_.ple_early = ple_early;
    }
    return true;
}

// The host's side of the window: each layer's ring, served as the GPU reaches it.
bool Verifier::run_serve(PoolMultiFn pool, void* user, std::string& err) {
    for (;;) {
        const int r = serve_poll(pool, user, err);
        if (r != 0) return r > 0;
        basalt::platform::cpu_relax();
    }
}

int Verifier::serve_poll(PoolMultiFn pool, void* user, std::string& err) {
    using namespace basalt::kernels;
    if (ar_on()) return 1;   // the graph plans every layer on the device
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    SessionState& ss = *ss_;
    const int T = fl_.T;
    const bool do_ple = fl_.do_ple, ple_early = fl_.ple_early;
    const uint32_t* const ple_rows = fl_.ple_rows.data();
    volatile uint32_t* const seq = h_seq_;
    volatile uint32_t* const flag = h_flag_;
    const auto run_plan = basalt::kernels::build_loop_schedule(g.n_layers, g.qsa_interval, lb_, le_);
    const int64_t steps = (int64_t) run_plan.size();
    while (fl_.k < steps) {
        const int64_t k = fl_.k;
        const int64_t l = run_plan[(size_t) k].layer;
        const uint32_t want = (uint32_t) (k + 1);
        if (!fl_.waiting) {
            fl_.waiting = true;
            // the step-9 E1b fix: this branch is re-entered after every `return 0` spin slice --
            // re-stamping wait_t0 made every ring log 'observed at 0 ms'. Stamp once per flight.
            // RB1-RB2 class fix (Sol-6.2 consult, 12-16): `fl_.spins` is NOT reset by run_begin()
            // (:228-229 reset k/waiting only), so a ring that timed out or completed with a nonzero
            // spin count left spins > 0; the NEXT flight's first wait saw spins != 0, skipped the
            // stamp, inherited a stale wait_t0 -- and the 120 s watchdog fired within the same
            // second ('verify: timed out at layer 0; 0 rings published', deterministic on round 2
            // of a reused server). spins is cleared two lines below, so 'once per flight' holds.
            fl_.wait_t0 = Clock::now();
            fl_.last_flush = Clock::now();
            fl_.spins = 0;
            progress_at("verify window: waiting for the GPU to reach layer", l);
        }
        if (*seq < want) {
            if ((++fl_.spins & 1023u) != 0) return 0;
            if (basalt::kernels::wait_abort_code() != 0) {   // the step-9 E1: a bounded device wait
                // aborted -- stop serving garbage rings; report the TRUE layer and dump at the wedge
                // (the v76/v87 strip[56] gate witness went with the drift-audit #11 pass; the
                // release_gpu_waits-BEFORE-dm_note words-only 0 ms arm stays).
                const bool drained = release_gpu_waits(0);
                const std::string words = dm_note();
                err = "verify: device wait aborted at layer " + std::to_string(l) + words + released_note(drained) + peer_released();
                return -1;
            }
            const auto now = Clock::now();
            if (now - fl_.last_flush > std::chrono::microseconds(2000)) {
                fl_.last_flush = now;
                const cudaError_t q = cudaStreamQuery(cs_);
                if (q != cudaErrorNotReady && *seq < want) {
                    const bool drained = release_gpu_waits(5000);
                    err = "verify: layer " + std::to_string(l) + " never rang (" +
                          (q == cudaSuccess ? std::string("graph finished") : std::string(cudaGetErrorString(q))) + ")" +
                          released_note(drained) + peer_released();
                    return -1;
                }
            }
            if (now - fl_.wait_t0 > std::chrono::seconds(120)) {   // the step-9 probe: 20 s could not cover a cold first CPU-tier dispatch
                // the caller ends the engine; no spin kernel may outlive it
                const std::string words = dm_note();   // read before the release overwrites them
                const bool drained = release_gpu_waits(5000);
                err = "verify: timed out at layer " + std::to_string(l) + words + released_note(drained) + peer_released();
                return -1;
            }
            return 0;
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        fl_.waiting = false;
        const Clock::time_point a = fl_.wait_t0;
        const Clock::time_point b = Clock::now();
        cur_layer_ = want - 1;
        set_plan_slot();
        const int n = T;
        progress_at("verify window: the CPU experts of layer", l);
        if (tail_on()) {   // the ring's own rows and tiers: the pool computes the CPU's entries only
            const basalt::kernels::DmRing& R = dm_->h_ring[k];
            sink_.ext_kind = R.kind;
            if (pool != nullptr)
                pool(user, dm_->h_x + (size_t) k * dm_->x_stride, R.ids, n, ss.k, h_ymiss_, l);
            sink_.ext_kind = nullptr;
        } else if (pool != nullptr)
            pool(user, h_x_, h_ids_, n, ss.k,
                 h_ymiss_, l);
        progress_tick();
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        if (*(volatile uint32_t*) h_flagA_ != want) {        // the pool did not publish a plan: an empty one
            sink_.counts[0] = 0;
            sink_.counts[1] = 0;
            sink_.counts[2] = 0;
            sink_.start[0] = 0;
            sink_.start2[0] = 0;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            *(volatile uint32_t*) h_flagA_ = want;
            raise_flag(h_flagB_, want);
        }
        // Layer 1's pre(1, 0) copies h_ple_ -> ple_ after Layer 0's wait_flag_ge(m_flag_, 1).
        // By collecting PLE here at k == 0 (after publishing flagA/flagB for Layer 0 so the GPU can run
        // Layer 0's VRAM experts, and before raising *flag = 1), the NVMe PLE reads overlap with both
        // MtpDrafter::draft and Layer 0's attention + router + expert execution!
        if (k == 0 && do_ple && !ple_early) {
            const Clock::time_point tp = Clock::now();
            if (!ss.ple.table->gather_batch(ple_rows, (size_t) T, h_ple_, err)) {
                release_gpu_waits(5000);
                (void) peer_released();
                return -1;
            }
            std::atomic_thread_fence(std::memory_order_seq_cst);
            basalt::platform::store_fence();
            ms_host += ms_since(tp);
        }
        *flag = want;
        if (tail_on() && dm_->warm != nullptr && k + 1 < steps) {   // the next step's warm-up
            const int64_t nl = run_plan[(size_t) (k + 1)].layer;
            CpuWarm& w = *dm_->warm;
            warm_pool_->idle_stop();
            w.layer = (int) nl;
            w.n_tok = std::min(n, (int) kVerifyMaxT);
            w.xq = dm_->h_xq + (size_t) k * dm_->xq_stride;
            w.res0 = dm_->shadow0.data() + (size_t) nl * g.n_expert;
            w.res1 = dm_->pdev >= 0 ? dm_->shadow1.data() + (size_t) nl * g.n_expert : nullptr;
            w.arrive.store(0, std::memory_order_relaxed);
            w.ready.store(0, std::memory_order_relaxed);
            w.blob = nullptr;
            warm_pool_->idle_start(&warm_job, &w, 2 * warm_pool_->active_workers());
        }
        ms_wait += std::chrono::duration<double, std::milli>(b - a).count();
        ms_pool += ms_since(b);
        ++fl_.k;
    }
    if (tail_on() && dm_->warm != nullptr) warm_pool_->idle_stop();
    return 1;
}

// The window's results are garbage when one of its bounded device waits timed out (wait_abort.hpp).
bool Verifier::window_intact(std::string& err) {
    const unsigned long long code = basalt::kernels::wait_abort_code();
    if (code == 0) return true;
    err = "verify: a device wait timed out (" + basalt::kernels::wait_abort_text(code) + "); the window is discarded; restart the engine";
    return false;
}

// The zero-doorbell graph plans every layer on the device and never rings h_seq_: the host raises the hand-off once,
// after the window's PLE rows are in h_ple_, and then only waits for the window's end.
void Verifier::ar_handoff() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    *(volatile uint32_t*) h_flag_ = 1;
    *(volatile uint32_t*) (h_flag_ + 8) = 1;
}

bool Verifier::ar_plan_intact(std::string& err) {
    if (!ar_on() || ar_forced_ || h_plan_err_ == nullptr || *(volatile uint32_t*) h_plan_err_ == 0) return true;
    *(volatile uint32_t*) h_plan_err_ = 0;   // the table changed under the window
    err = "verify: the zero-doorbell plan met an expert that is not in VRAM (the residency table changed during the window)";
    return false;
}

// The window's end: the GPU's finish, the profile, and on the last stage the head's picks.
bool Verifier::run_end(int32_t* out, std::string& err) {
    using namespace basalt::kernels;
    const OnDevice on_device(device_);
    const ModelGeometry& g = *g_;
    DecodeGaps& gm = decode_gaps();
    const int T = fl_.T;
    const int64_t pos0 = fl_.pos0;
    const bool sampled = fl_.sampled, biased = fl_.biased, early_sample = fl_.early_sample, probe = fl_.probe;
    progress_at("verify window: waiting for the GPU to finish the window (flags A/B/M raised)", (int64_t) T);
    // a window the GPU never finishes (a spin kernel that never sees its flag) holds the host here; the stall watchdog
    // then releases every verifier's GPU waits (release_live_verifiers) before it ends the engine, so no spin kernel
    // outlives the process - which could leave the GPU in a lost state.  The wait itself stays a blocking sync: polling
    // with cudaStreamQuery here would cost decode time (a core calling the driver beside the expert workers).
    // the step-9 Qwen4Max 6.3: a commit forked in the last post() ran on lz_s_ -- the window's cs_
    // sync does not cover it, and cseen is never reset between windows, so an orphan's 60 s bound
    // burns against the NEXT window's marks and sets the sticky abort on a healthy window.
    // PB7 diagnostic (ADAMANT_PB7_TRACE=1): the window's identity, the mode flags, and BOTH syncs'
    // returns kept apart -- the bare "verify: <err>" emitter is :473's cs_ sync; a fault that
    // surfaces at a LATER site (a checkpoint event, the next window) still names its own window here.
    static const bool pb7_trace = pb7_launch_trace();
    const cudaError_t lze = (lz_s_ != nullptr) ? cudaStreamSynchronize(lz_s_) : cudaSuccess;
    const cudaError_t se = cudaStreamSynchronize(cs_);
    // [pb7c-l fix] Sol artifact 1 at the run_end seam: the serve path samples in run_begin
    // (:254, pre-capture) and reads h_out_ here post-replay; the graph re-records the sample
    // kernel, so head_logits_ + h_out_ at THIS sync are the exact per-row values of the
    // replayed window. --profile + ADAMANT_PB7_LOGITS=1; host readback, no kernel change.
    if (basalt::core::diagnostics().profile && getenv("ADAMANT_PB7_LOGITS") != nullptr && head_logits_ != nullptr) {
        const int64_t NV = (int64_t) n_vocab_;
        // head_logits_ is a DEVICE word (lifecycle.cpp b.take): read it back once per window into
        // a static host staging buffer (the row scan below is then plain host memory).
        static float* stage = nullptr;
        static int64_t stage_rows = 0;
        const int rows_want = T < kVerifyHostMaxT ? T : kVerifyHostMaxT;
        if (stage == nullptr || (int64_t) rows_want > stage_rows) {
            if (stage != nullptr) cudaFreeHost(stage);
            const int64_t nb = (int64_t) rows_want * NV * (int64_t) sizeof(float);
            if (cudaMallocHost((void**) &stage, (size_t) nb) != cudaSuccess) { stage = nullptr; }
            else stage_rows = rows_want;
        }
        if (stage != nullptr &&
            cudaMemcpy(stage, head_logits_, (size_t) rows_want * (size_t) NV * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
        for (int t = 0; t < rows_want; ++t) {
            const float* row = stage + (size_t) t * (size_t) NV;
            int best = 0;
            float b0 = row[0], b1 = 0.f, b2 = 0.f;
            int i1 = 0, i2 = 0;
            for (int64_t v = 1; v < NV; ++v) {
                const float x = row[v];
                if (x > b0) { b2 = b1; i2 = i1; b1 = b0; i1 = best; b0 = x; best = (int) v; }
                else if (x > b1) { b2 = b1; i2 = i1; b1 = x; i1 = (int) v; }
                else if (x > b2) { b2 = x; i2 = (int) v; }
            }
            basalt::log::info("pb7c-l", "win %llu row %d: id=%d v=%.4f top2=%d/%.4f top3=%d/%.4f emitted=%d",
                              (unsigned long long) windows, t, best, b0, i1, b1, i2, b2,
                              ((volatile int32_t*) h_out_)[t]);
        }
        }
    }
    const cudaError_t pb7_sticky = pb7_trace ? cudaGetLastError() : cudaSuccess;   // peek+clear; re-posted below
    gm.mark(-1);
    const bool dm_ok = dm_end(err);
    if (!window_intact(err) || !dm_ok) {
        if (pb7_trace)   // the FIRST sync to observe the fault names itself here (dm_end's peer/tail
                         // stream or the wait_abort code) -- before the caller overwrites err at :505
            basalt::log::warn("basalt pb7", "window T %d pos %lld EARLY exit: %s", T, (long long) pos0, err.c_str());
        return false;
    }
    if (pb7_trace) {
        basalt::log::warn("basalt pb7", "window T %d pos %lld ar %d lazy %d commit_pend %d in_place %d gs_split %d gs_live %d: lz %s, cs %s, sticky %s",
                          T, (long long) pos0, (int) ar_on(), (int) lazy_on(), (int) commit_pending_, in_place_run_,
                          (int) gs_split_, (int) gs_live_, cudaGetErrorString(lze), cudaGetErrorString(se),
                          cudaGetErrorString(pb7_sticky));
        // ADAMANT_PB7_MAP=1 (with --profile 1): the mapped stamp word holds the stages the GPU
        // reached before the async fault -- dump EVERY non-zero entry (layer.stage=t), not just the
        // max: absent stages read 0 (never published), and a late stamp after the max would expose
        // an out-of-order branch write. Gated on the sticky flag (not just se): the ar_off=1 variant
        // faults at a LATER sync while the window's own cs_ returns clean.
        if (prof_on_ && prof_ != nullptr && (se != cudaSuccess || pb7_sticky != cudaSuccess)) {
            const int npf = (int) (g.n_layers * kProfPer + 8);
            int last_i = -1; unsigned long long last_t = 0, nz = 0;
            std::string dump;
            for (int i = 0; i < npf; ++i)
                if (prof_[i]) {
                    ++nz;
                    if (prof_[i] > last_t) { last_t = prof_[i]; last_i = i; }
                    if (nz <= 48) {
                        char b[48];
                        std::snprintf(b, sizeof b, " %d.%d=%llu", i / (int) kProfPer, i % (int) kProfPer, prof_[i] % 1000000000ull);
                        dump += b;
                    }
                }
            basalt::log::warn("basalt pb7", "stamps %llu set, last %d (layer %d stage %d) t %llu ns:%s%s",
                              nz, last_i, last_i >= 0 ? last_i / (int) kProfPer : -1,
                              last_i >= 0 ? last_i % (int) kProfPer : -1, last_t, dump.c_str(),
                              nz > 48 ? " ...truncated" : "");
        }
    }
    if (hs_two_ && head_screened_ && basalt::kernels::q80p_vhead_link_failed(hs_link_)) {
        err = "verify: the peer's share of the head did not answer; the window is discarded; restart the engine";
        return false;
    }
    if (se != cudaSuccess) { err = std::string("verify: ") + cudaGetErrorString(se); return false; }
    if (!basalt::core::cuda_drain_error("the verify window's end")) {
        err = "verify: an error latched at the window's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    if (fl_.do_ple && ple_dev_ != nullptr) {   // --exp ple_dev=2: the device's rows against the host's
        const size_t nf = (size_t) T * (size_t) g.n_embd;
        std::vector<float> dv(nf);
        basalt::core::device_copy(dv.data(), ple_, nf * 4, cudaMemcpyDeviceToHost);
        size_t bad = 0, first = nf;
        for (size_t i = 0; i < nf; ++i)
            if (std::memcmp(&dv[i], &h_ple_[i], 4) != 0) { ++bad; if (first == nf) first = i; }
        if (bad > 0)
            basalt::log::warn("basalt ple", "check: T %d pos %lld prev %d %d tok0 %d: %zu of %zu differ, first %zu (%g vs %g)", T,
                              (long long) pos0, h_pprev_[0], h_pprev_[1], h_tok_[0], bad, nf, first, dv[first], h_ple_[first]);
    }
    constexpr int64_t wstat_every = 200;   // windows per report
    if (tail_on() && dm_->wstat != nullptr && (dm_->wstat_t += T, ++dm_->wstat_windows == wstat_every)) {
        // --wait-stats: the last wstat_every windows' counters
        std::vector<unsigned long long> w((size_t) kDmStatWords);
        basalt::core::device_copy(w.data(), dm_->wstat, w.size() * 8, cudaMemcpyDeviceToHost);
        cudaMemset(dm_->wstat, 0, w.size() * 8);
        const double nw = (double) dm_->wstat_windows;
        basalt::log::raw("basalt verify: dm_wait over %lld windows (avg T %.2f):\n%s", (long long) dm_->wstat_windows,
                     dm_->wstat_t / nw, basalt::kernels::dec_moe_stats_text(w.data(), nw).c_str());
        dm_->wstat_windows = 0;
        dm_->wstat_t = 0;
    }
    // the window does not retire the commit: whoever reads the session from the host or another stream calls wait_commit(),
    // and a finished event is noticed here at no cost
    if (commit_pending_ && cudaEventQuery(commit_done_) == cudaSuccess) commit_pending_ = false;
    if (commit_pending_) (void) cudaGetLastError();   // absorb the query's NotReady: the old ev_chk brackets cleared the slot every capture phase (DRIFT-AUDIT-2026-12-12)
    progress_at("verify window: waiting for the expert copies", (int64_t) T);
    gm.mark(0);
    if (prof_on_) collect_profile();   // the window's GPU stage stamps
    // [pb7c-o] Sol r7 §5-7: the independent HC8 oracle replay for the captured layer-0 read --
    // hc8_gr_read_multi (own g_scratch[device], independent of g_hc_sync/g_slot; two plain
    // kernels at T=1) on the snapshotted R + original weight keys (its own hc8_view() lookup),
    // then native_quantize_q8_1 of both mixed vectors for the two Q8_1 comparisons (§7).
    // One-shot: the first post-capture window; the sync excludes concurrent scratch users.
    // [pb7c-mix] the two-column witness readback (columns 0 and 1089): per-quantity rows for
    // the four streams -- compare against the numpy chain on the registered HC8 copies.
    if (mix_witness_ != nullptr && getenv("ADAMANT_PB7_MIX") != nullptr && last_pos0_ >= 0) {
        static kernels::HcMixWitness mw_h;   // one dump per serve (the graph rewrites the device block every window)
        static bool dumped = false;
        // [pb7c-mix fix2] Sol r12 §6: report the mix witness from the SAME executed window as
        // the oracle replay when both are on (one token identity for both data sets) -- hold
        // the dump until the oracle's ready marker fires, else fall back to mix_ready alone.
        uint32_t mready = 0;
        if (mix_ready_d_ != nullptr) cudaMemcpy(&mready, mix_ready_d_, sizeof mready, cudaMemcpyDeviceToHost);
        uint32_t oready = 0;
        if (oracle_ready_d_ != nullptr) cudaMemcpy(&oready, oracle_ready_d_, sizeof oready, cudaMemcpyDeviceToHost);
        const bool same_window = mready != 0 && (oracle_dev_ == nullptr || oready != 0);   // MIX-only runs: oracle_dev_ null => mix marker suffices
        if (!dumped && same_window && cudaMemcpy(&mw_h, mix_witness_, sizeof mw_h, cudaMemcpyDeviceToHost) == cudaSuccess) {
            dumped = true;
            int32_t otok = -1;
            if (oracle_tok_dev_ != nullptr) cudaMemcpy(&otok, oracle_tok_dev_, sizeof otok, cudaMemcpyDeviceToHost);
            basalt::log::info("pb7c-mix", "window token=%d snap_token=%d pos=%lld (same-execution coupling, r12 §6)",
                              (int) last_tokens_[0], (int) otok, (long long) last_pos0_);
            for (int w = 0; w < 2; ++w) {
                const int col = w == 0 ? 0 : 1089;
                basalt::log::info("pb7c-mix", "col %d rs=%.9g,%.9g,%.9g,%.9g px=%.9g,%.9g,%.9g,%.9g xn=%.9g,%.9g,%.9g,%.9g",
                                  col, mw_h.rs[w][0], mw_h.rs[w][1], mw_h.rs[w][2], mw_h.rs[w][3],
                                  mw_h.px[w][0], mw_h.px[w][1], mw_h.px[w][2], mw_h.px[w][3],
                                  mw_h.xn[w][0], mw_h.xn[w][1], mw_h.xn[w][2], mw_h.xn[w][3]);
                basalt::log::info("pb7c-mix", "col %d gate=%.9g,%.9g,%.9g,%.9g sigmoid=%.9g,%.9g,%.9g,%.9g gated=%.9g,%.9g,%.9g,%.9g mixed=%.9g",
                                  col, mw_h.gate[w][0], mw_h.gate[w][1], mw_h.gate[w][2], mw_h.gate[w][3],
                                  mw_h.sigmoid[w][0], mw_h.sigmoid[w][1], mw_h.sigmoid[w][2], mw_h.sigmoid[w][3],
                                  mw_h.gated[w][0], mw_h.gated[w][1], mw_h.gated[w][2], mw_h.gated[w][3], mw_h.mixed[w]);
                basalt::log::info("pb7c-mix", "col %d lo0..7=%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g,%.6g lo[1089-in-row if w1]=%.6g",
                                  col, mw_h.lo[w][0], mw_h.lo[w][1], mw_h.lo[w][2], mw_h.lo[w][3],
                                  mw_h.lo[w][4], mw_h.lo[w][5], mw_h.lo[w][6], mw_h.lo[w][7], mw_h.lo[w][1089 % 256]);
                for (int c = 0; c < 4; ++c) {
                    int8_t q0 = mw_h.staged_q[w][c][0]; uint16_t s0 = mw_h.staged_s[w][c][0];
                    basalt::log::info("pb7c-mix", "col %d stream %d staged q[0]=%d s[0]=0x%04x q[255]=%d",
                                      col, c, (int) q0, s0, (int) mw_h.staged_q[w][c][255]);
                    // [pb7c-mix2] Sol r13 §3: the ldmatrix fragment words, the af activation
                    // words (h=0 pass) and the accumulator progression per scale group.
                    basalt::log::info("pb7c-mix", "col %d s%d qf[0]=%u,%u,%u,%u qf[7]=%u,%u,%u,%u af=%u,%u,%u,%u",
                                      col, c,
                                      mw_h.q_frag[w][c][0][0], mw_h.q_frag[w][c][0][1], mw_h.q_frag[w][c][0][2], mw_h.q_frag[w][c][0][3],
                                      mw_h.q_frag[w][c][7][0], mw_h.q_frag[w][c][7][1], mw_h.q_frag[w][c][7][2], mw_h.q_frag[w][c][7][3],
                                      mw_h.af_u[w][c][0][0], mw_h.af_u[w][c][0][1], mw_h.af_u[w][c][0][2], mw_h.af_u[w][c][0][3]);
                    basalt::log::info("pb7c-mix", "col %d s%d acc g0=%.6g,%.6g,%.6g,%.6g g4=%.6g,%.6g,%.6g,%.6g g7=%.6g,%.6g,%.6g,%.6g",
                                      col, c,
                                      mw_h.acc_prog[w][c][0][0], mw_h.acc_prog[w][c][0][1], mw_h.acc_prog[w][c][0][2], mw_h.acc_prog[w][c][0][3],
                                      mw_h.acc_prog[w][c][4][0], mw_h.acc_prog[w][c][4][1], mw_h.acc_prog[w][c][4][2], mw_h.acc_prog[w][c][4][3],
                                      mw_h.acc_prog[w][c][7][0], mw_h.acc_prog[w][c][7][1], mw_h.acc_prog[w][c][7][2], mw_h.acc_prog[w][c][7][3]);
                }
            }
        }
    }
    uint32_t orc_ready = 0;
    if (!oracle_reported_ && oracle_dev_ != nullptr && oracle_ready_d_ != nullptr &&
        cudaMemcpy(&orc_ready, oracle_ready_d_, sizeof orc_ready, cudaMemcpyDeviceToHost) == cudaSuccess && orc_ready != 0) {
        oracle_reported_ = true;   // [pb7c-o fix A/B] one successful replay per serve; the marker proves the EXECUTED graph ran the snapshot nodes
        float* d = oracle_dev_;
        float* f_rs = d + 8192;             // fused: rs4 lo256 inj4 mixed2048 (captured in record_layer)
        float* o_rs = f_rs + 2312;          // oracle outputs (same layout)
        unsigned char* qx = reinterpret_cast<unsigned char*>(d + (8192 + 2 * 2312));   // [0] fused xq, [1] oracle xq, [2] requant fused
        FusedGrArgs ref{};
        ref.R = d; ref.apply = false;
        ref.w_norm = oracle_w_norm_; ref.w_down = oracle_w_down_;
        ref.w_up = oracle_w_up_; ref.w_inject = oracle_w_inject_; ref.eps = oracle_eps_;
        ref.rs = o_rs; ref.lo = o_rs + 4; ref.inject_out = o_rs + 260; ref.mixed = o_rs + 264;
        ref.abort = basalt::kernels::wait_abort_device_word();   // [pb7c-o fix D] the round-7 §5 form was never wired
        const bool ok = hc8_gr_read_multi(&ref, 1, 2048, 4, cs_);
        native_quantize_q8_1(o_rs + 264, qx + 2304, 2048, 1, cs_);        // oracle mixed -> Q8_1
        native_quantize_q8_1(f_rs + 264, qx + 2 * 2304, 2048, 1, cs_);    // fused mixed -> Q8_1 (requant)
        const cudaError_t se = cudaStreamSynchronize(cs_);
        const unsigned long long aw = wait_abort_code();
        float fr[4 + 256 + 4 + 2048], ors[4 + 256 + 4 + 2048];
        const bool rd = ok && se == cudaSuccess && aw == 0 &&
            cudaMemcpy(fr, f_rs, sizeof fr, cudaMemcpyDeviceToHost) == cudaSuccess &&
            cudaMemcpy(ors, o_rs, sizeof ors, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!ok) basalt::log::error("pb7c-o", "hc8_gr_read_multi REFUSED (registry miss or geometry) -- comparison invalid");
        else if (!rd) basalt::log::error("pb7c-o", "replay sync=%d abort=%llu -- comparison invalid", (int) se, aw);
        else {
            unsigned char fx[2304], ox[2304], rx[2304];
            cudaMemcpy(fx, qx, sizeof fx, cudaMemcpyDeviceToHost);
            cudaMemcpy(ox, qx + 2304, sizeof ox, cudaMemcpyDeviceToHost);
            cudaMemcpy(rx, qx + 2 * 2304, sizeof rx, cudaMemcpyDeviceToHost);
            auto stat = [&](const char* nm, const float* a, const float* b, int n) {
                double mx = 0.0, l2a = 0.0, l2b = 0.0, dot = 0.0; int mi = -1; int fa = 0, fb = 0;
                for (int i = 0; i < n; ++i) {
                    if (std::isfinite(a[i])) ++fa; if (std::isfinite(b[i])) ++fb;
                    l2a += (double) a[i] * a[i]; l2b += (double) b[i] * b[i]; dot += (double) a[i] * b[i];
                    const double e = std::fabs((double) a[i] - b[i]);
                    if (e > mx) { mx = e; mi = i; }
                }
                double sd = 0.0;   // [pb7c-o fix D] true relative L2: sqrt(sum (a-b)^2) / ||a||
                for (int i = 0; i < n; ++i) sd += ((double) a[i] - b[i]) * ((double) a[i] - b[i]);
                const double na = std::sqrt(l2a);
                basalt::log::info("pb7c-o", "%s n=%d fin=%d/%d max=%.6g@%d%s cos=%.6g relL2=%.4g",
                                  nm, n, fa, fb, mx, mi, mi >= 0 ? "" : " (never written)",
                                  std::sqrt(l2a * l2b) > 0 ? dot / std::sqrt(l2a * l2b) : 0.0, na > 0 ? std::sqrt(sd) / na : 0.0);
                return mi;
            };
            // [pb7c-r1] CPU out_full.txt logs only mean/std/min/max per stage -- compare the
            // fused mixed_ DISTRIBUTION (std discriminates gr_attn_mixed 0.80985 vs gdn_out
            // 0.46775 vs gr_ffn_mixed 0.23503 at tok=0/layer=0 without needing index 0).
            auto dist = [&](const char* nm, const float* x, int n) {
                double sum = 0.0, sq = 0.0; float mn = x[0], mx = x[0];
                for (int i = 0; i < n; ++i) { sum += x[i]; sq += (double) x[i] * x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
                const double mean = sum / n;
                basalt::log::info("pb7c-r1", "%s n=%d mean=%.9e std=%.9e min=%.6e max=%.6e", nm, n, mean,
                                  std::sqrt(sq / n - mean * mean), mn, mx);
            };
            {
                dist("fused_mixed", fr + 264, 2048);
                dist("oracle_mixed", ors + 264, 2048);
                dist("fused_lo", fr + 4, 256);
            }
            // [pb7c-o fix C] validate the captured residual BEFORE arbitrating: R statistics +
            // the host-computed expected rs per stream (round-8 §4-C).
            {
                float* snapR = oracle_dev_;
                float hr[8192];
                cudaMemcpy(hr, snapR, sizeof hr, cudaMemcpyDeviceToHost);
                double sum = 0.0, mx = 0.0, l2 = 0.0; int fin = 0;
                double ssc[4] = {0, 0, 0, 0};
                for (int i = 0; i < 8192; ++i) {
                    if (std::isfinite(hr[i])) ++fin;
                    sum += hr[i]; const double a = std::fabs((double) hr[i]); if (a > mx) mx = a;
                    l2 += (double) hr[i] * hr[i];
                    ssc[i / 2048] += (double) hr[i] * hr[i];
                }
                dist("captured_R", hr, 8192);   // vs CPU R_in mean -2.459e-06 std 9.260e-03
                int32_t otok = -1;
                if (oracle_tok_dev_) cudaMemcpy(&otok, oracle_tok_dev_, sizeof otok, cudaMemcpyDeviceToHost);
                basalt::log::info("pb7c-o", "input token=%d pos=%lld T=1 ready=%u snap_token=%d match=%d R[0]=%.6g sum=%.6g absmax=%.6g l2=%.6g finite=%d/8192 expected_rs=%.6g,%.6g,%.6g,%.6g",
                                  (int) last_tokens_[0], (long long) last_pos0_, orc_ready, (int) otok, (int) (otok == last_tokens_[0]), hr[0], sum, mx, std::sqrt(l2), fin,
                                  1.0 / std::sqrt(ssc[0] / 2048.0 + oracle_eps_), 1.0 / std::sqrt(ssc[1] / 2048.0 + oracle_eps_),
                                  1.0 / std::sqrt(ssc[2] / 2048.0 + oracle_eps_), 1.0 / std::sqrt(ssc[3] / 2048.0 + oracle_eps_));
                // [pb7c-o diag5] offline: 1/sqrt(ss_total/8192 + 1e-6) == 298.583 (l2=0.2893)
                // => the R snapshot is REAL (zero-R would print 1000); yet all four per-stream
                // expected_rs are identical (298.583) -- log the ssc[] split to see whether the
                // 4 streams' rows are degenerate/equal.
                basalt::log::info("pb7c-o", "R ssc=%.6e,%.6e,%.6e,%.6g -> rs %.6g,%.6g,%.6g,%.6g (ss_total/8192=%.6g)",
                                  ssc[0], ssc[1], ssc[2], ssc[3],
                                  1.0 / std::sqrt(ssc[0] / 2048.0 + oracle_eps_), 1.0 / std::sqrt(ssc[1] / 2048.0 + oracle_eps_),
                                  1.0 / std::sqrt(ssc[2] / 2048.0 + oracle_eps_), 1.0 / std::sqrt(ssc[3] / 2048.0 + oracle_eps_),
                                  (ssc[0] + ssc[1] + ssc[2] + ssc[3]) / 8192.0);
                basalt::log::info("pb7c-o", "raw fused rs=%.6g,%.6g,%.6g,%.6g lo0..3=%.6g,%.6g,%.6g,%.6g inj=%.6g,%.6g,%.6g,%.6g | oracle rs=%.6g,%.6g,%.6g,%.6g lo0..3=%.6g,%.6g,%.6g,%.6g inj=%.6g,%.6g,%.6g,%.6g mixed0..3=%.6g,%.6g,%.6g,%.6g",
                                  fr[0], fr[1], fr[2], fr[3], fr[4], fr[5], fr[6], fr[7], fr[260], fr[261], fr[262], fr[263],
                                  ors[0], ors[1], ors[2], ors[3], ors[4], ors[5], ors[6], ors[7], ors[260], ors[261], ors[262], ors[263],
                                  ors[264], ors[265], ors[266], ors[267]);
            }
            stat("rs", fr, ors, 4);
            stat("lo", fr + 4, ors + 4, 256);
            stat("inject", fr + 260, ors + 260, 4);
            stat("mixed", fr + 264, ors + 264, 2048);
            int dq1 = 0, dq2 = 0, m1 = -1, m2 = -1;
            for (int i = 0; i < 2304; ++i) { if (fx[i] != rx[i]) { ++dq1; if (m1 < 0) m1 = i; } if (rx[i] != ox[i]) { ++dq2; if (m2 < 0) m2 = i; } }
            basalt::log::info("pb7c-o", "q8_1 inline-vs-requant-fused %d/2304 B first@%d | requant-fused-vs-oracle %d/2304 B first@%d | token=%d pos=%lld",
                              dq1, m1, dq2, m2, (int) last_tokens_[0], (long long) last_pos0_);
        }
    }
    gm.mark(1);
    // ---- a sampled or penalized request: the head's sampling again, host-side so its parameters are this call's
    // own (a captured kernel would replay the same draws forever).  Row t's draw is Philox(seed, pos0 + t): tied to
    // the position it samples, not to how the text was cut into windows, so a seed replays the same text whatever
    // the drafts were. Exact: a rejected row's draw is discarded, and no kept decision depends on a reused draw.
    if (le_ < g.n_layers) {   // a layer split's earlier stage: the hand-off is written (synced above)
        ++windows;
        return true;
    }
    if (head_sampling_ && (sampled || hist_d_ != nullptr || biased) && !early_sample) {
        SamplerParams sp = sampling_;
        if (phase_.active()) sp.temperature = phase_.think_temperature;
        sp.counter = (uint64_t) pos0;
        if (sampled) { sp.top_ids = m_top_; sp.n_top = kTopIds; }
        if (sampler_list_len(sp.top_k, (int) n_vocab_) > kSamplerNarrowMax && sampled && !exact_head_rows(T, err))
            return false;
        sample_tokens_probe(head_logits_, T, (int) n_vocab_, hist_d_, hist_len_, sp, m_out_, probe ? m_q_ : nullptr,
                            probe ? T - 1 : 0, probe ? m_qp_ : nullptr, cs_);
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {   // m_out_ is the mapped h_out_: synced, it is readable
            err = "verify: the head sampling failed";
            return false;
        }
    }
    gm.mark(2);
    for (int t = 0; t < T; ++t) out[t] = ((volatile int32_t*) h_out_)[t];
    if (phase_.enabled) phase_.observe(reinterpret_cast<const int32_t*>(out), T);
    gm.mark(3);
    ++windows;
    progress_at("decode");
    progress_beat();
    return true;
}

void Verifier::set_plan_slot() {
    const int64_t cap = sink_.cap;
    int32_t* base = h_plan_;
    const int64_t i32 = 4 + (cap + 1) + cap + cap;
    const int64_t ptr_off = (i32 + 1) & ~1ll;
    sink_.counts = base;
    sink_.start = base + 4;
    sink_.dst = sink_.start + cap + 1;
    sink_.tok = sink_.dst + cap;
    sink_.ptr = (unsigned long long*) (base + ptr_off);
    sink_.ptr2 = sink_.ptr + cap;
    sink_.start2 = base + ptr_off + 4 * cap;
    sink_.ext_kind = nullptr;   // the host-planned sink carries no device kind table
    sink_.staging_cap = kStagingHost;
}

// Flag B only rises.
void Verifier::raise_flag(uint32_t* flag, uint32_t value) {
    // Upstream v0.7.1 shape (DEVIATIONS row 46, reverted 2026-12-12). The step-9 rewrite added a
    // volatile initial load, relaxed CAS tags and a trailing store_fence on top of the 'stale cached
    // line' diagnosis -- which the hunt itself later recorded as WRONG: raise_flag is not in the
    // solo lane's live path (the combine polls m_flag_ = h_flag_, raised by *flag = want in
    // serve_poll). The Qwen4Max argument for the loop over a plain load-compare-store still holds
    // and is upstream's: lock cmpxchg is a full barrier on x86 whatever the memory-order tags say,
    // so the CAS fails against release_gpu_waits' concurrent UINT32_MAX store and can never lower
    // the word. Same reasoning as publish_plan's volatile store, minus the dead-lane annotations.
    std::atomic_ref<uint32_t> f(*flag);
    uint32_t cur = f.load();
    while (cur < value && !f.compare_exchange_strong(cur, value)) {}
}

// The PCIe groups are planned: raise flag B for the layer (the graph waits for it before staging them).
void Verifier::raise_flag_b(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    raise_flag(v->h_flagB_, v->cur_layer_ + 1);
}

void Verifier::publish_plan(void* ctx) {
    Verifier* v = (Verifier*) ctx;
    basalt::platform::store_fence();
    *(volatile uint32_t*) v->h_flagA_ = v->cur_layer_ + 1;
}

}  // namespace basalt::core

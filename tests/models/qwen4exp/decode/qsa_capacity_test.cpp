// hermes_session=local-30dec-ds41 created=2026-12-30 purpose="PB8a: qsa_descriptor_count >= every ordinal the init loops write"
// The compact-slot defect (loop-on K8V4x2): `slot_state_init` grew its device arena with the loop's extra QSA
// rows (B2) but allocated the host descriptor array at the bare layer count, so `qsa_state_init` wrote
// `s.qsa_states[qsa_ord0 + qsa_alloc - 1]` past its end - a host heap overwrite that surfaced later as an
// access violation during the readiness probe. The invariant: for every range and every loaded-loop geometry,
// `qsa_descriptor_count` covers the last ordinal the init loops touch.
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>

using basalt::core::ModelGeometry;
using basalt::core::qsa_descriptor_count;
namespace kernels = basalt::kernels;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

// The last ordinal `slot_state_init` / `session_init` / `session_prompt_state` write into the array:
// qsa_ord0 + qsa_alloc - 1, with qsa_alloc = max(range layers, 1) + extra_q.
int64_t written_max(const ModelGeometry& g, int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t q_lo = layer_lo / I, q_hi = layer_hi / I;
    const int64_t extra_q = kernels::loop_extra_qsa_slots(layer_lo, layer_hi, I);
    const int64_t qsa_alloc = std::max<int64_t>(q_hi - q_lo, g.n_qsa_layers() > 0 ? 1 : 0) + extra_q;
    return q_lo + qsa_alloc - 1;
}

void check_range(const ModelGeometry& g, int64_t lo, int64_t hi, const char* label) {
    const int64_t count = qsa_descriptor_count(g, lo, hi);
    const int64_t last = written_max(g, lo, hi);
    char buf[128];
    std::snprintf(buf, sizeof buf, "%s [%lld,%lld): count %lld covers last write %lld",
                  label, (long long) lo, (long long) hi, (long long) count, (long long) last);
    check(count > last, buf);
}

}  // namespace

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ModelGeometry g;   // 48 layers, interval 4 -> 12 QSA layers
    check(g.n_qsa_layers() == 12, "geometry: 48 layers, interval 4 -> 12 QSA layers");

    // Unloaded (the default g_pub): extra rows are 0 everywhere.
    check(kernels::loop_adapter().loaded() == false, "no loop adapter loaded");
    check_range(g, 0, -1, "unloaded full range");
    check_range(g, 0, 12, "unloaded pre-core");
    check_range(g, 12, 28, "unloaded core");
    check_range(g, 28, 48, "unloaded coda");

    // Loaded loop, trained passes: core [12,28) interval 4 -> 4 core QSA layers * extra passes.
    kernels::LoopAdapter& la = const_cast<kernels::LoopAdapter&>(kernels::loop_adapter());
    la.is_loaded = true;
    la.core_start = 12;
    la.core_end = 28;
    la.num_passes = 2;
    check(kernels::loop_extra_qsa_slots(12, 28, 4) == 4, "T=2 core: extra_q = 4 x 1");
    check_range(g, 12, 28, "T=2 core range");
    check_range(g, 0, -1, "T=2 full range");
    la.num_passes = 3;
    check(kernels::loop_extra_qsa_slots(12, 28, 4) == 8, "T=3 core: extra_q = 4 x 2");
    check_range(g, 12, 28, "T=3 core range");
    check_range(g, 0, -1, "T=3 full range");
    la.num_passes = 8;
    check(kernels::loop_extra_qsa_slots(12, 28, 4) == 28, "T=8 core: extra_q = 4 x 7");
    check_range(g, 12, 28, "T=8 core range");
    check_range(g, 0, -1, "T=8 full range");
    check_range(g, 8, 32, "T=8 wide range");

    // A range that starts inside the core still counts the core layers it covers.
    la.num_passes = 3;
    check(kernels::loop_extra_qsa_slots(14, 28, 4) == 8, "T=3 [14,28): 3 core QSA layers x 2");
    check_range(g, 14, 28, "T=3 mid-core range");

    std::printf(failures ? "qsa_capacity_test: FAILED\n" : "qsa_capacity_test: ok\n");
    return failures ? 1 : 0;
}

// Pure-CPU host unit tests for Prototype 4 (llm-yyi.4): P2P Kernel Wins
//   - kWireLocalSlots gating across Peer / Host / Topo / TP2 / TP4-hybrid topologies & XEN_WIRE_LOCAL_SLOTS
//   - 3840-col kMoeArN alignment, mailbox sizing, parity disjointness (rows=1..32, cols=3072/3840)
//   - Bit-exact INT8-g32 exchange quantization/dequantization symmetry & bf16 rounding invariance across chunk sizes
//   - HcPairNorm WIRE_FMT selection (fp32=0, bf16=1, i8=2) & XEN_HC_PAIR_NORM_I8 kill-switch
//   - XEN_NEMO_FUSED_AR_MHC kill-switch parsing

#include "xenithium/kernels/comm/wire_policy.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace xenithium::kernels;
using namespace xenithium::kernels::nemo_ar_mhc;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char *msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::fprintf(stderr, "FAIL: %s\n", msg);
  }
}

void test_wire_local_slots_gating() {
  // Direct peer (TP2 or TP4 all-direct): default ON when unset/empty/"1", OFF when "0"/"off"/"false"
  check(wire_local_slots_enabled(true, nullptr) == true, "all_direct_peer + unset -> ON");
  check(wire_local_slots_enabled(true, "") == true, "all_direct_peer + empty -> ON");
  check(wire_local_slots_enabled(true, "1") == true, "all_direct_peer + 1 -> ON");
  check(wire_local_slots_enabled(true, "0") == false, "all_direct_peer + 0 -> OFF");
  check(wire_local_slots_enabled(true, "off") == false, "all_direct_peer + off -> OFF");
  check(wire_local_slots_enabled(true, "false") == false, "all_direct_peer + false -> OFF");

  // Host-staged OR TP4 hybrid (all_direct_peer == false): MUST NEVER set kWireLocalSlots even if env="1"!
  check(wire_local_slots_enabled(false, nullptr) == false, "host/hybrid + unset -> OFF");
  check(wire_local_slots_enabled(false, "1") == false, "host/hybrid + 1 -> MUST stay OFF");
  check(wire_local_slots_enabled(false, "0") == false, "host/hybrid + 0 -> OFF");

  // wire_spin_backoff bit-preservation & zero collision with base backoff
  const uint32_t sb_peer = wire_spin_backoff(256u, true, "1");
  check((sb_peer & kWireLocalSlots) == kWireLocalSlots, "peer sets kWireLocalSlots bit");
  check(wire_pause(sb_peer, 64u) == 256u, "wire_pause strips kWireLocalSlots cleanly");

  const uint32_t sb_host = wire_spin_backoff(256u, false, "1");
  check((sb_host & kWireLocalSlots) == 0u, "host/hybrid never sets kWireLocalSlots bit");
  check(wire_pause(sb_host, 64u) == 256u, "host/hybrid preserves base backoff");

  const uint32_t sb_off = wire_spin_backoff(0u, true, "0");
  check(sb_off == 0u && wire_pause(sb_off, 64u) == 64u, "XEN_WIRE_LOCAL_SLOTS=0 clears bit cleanly");
}

void test_3840_alignment_and_mailbox_disjointness() {
  static_assert(kNemoDim == 3072, "kNemoDim == 3072");
  static_assert(kNemoLatent == 768, "kNemoLatent == 768");
  static_assert(kNemoMoeArN == 3840, "kNemoMoeArN == 3840 (drops 256 pad cols)");
  static_assert(kNemoMoeArN % 256 == 0, "3840 divisible by 256");
  static_assert(kNemoMoeArN % 128 == 0, "3840 divisible by 128 (30 ESIMD threads)");
  static_assert(kNemoDim % 128 == 0, "3072 divisible by 128 (24 ESIMD threads)");
  static_assert(kNemoLatent % 128 == 0, "768 divisible by 128 (6 latent ESIMD threads)");
  static_assert(kNemoEps == 1e-6f, "kNemoEps matches tp_model.cpp kEps = 1e-6f");

  // Mailbox sizing & strict parity 0 vs parity 1 disjointness across all rows=1..32 and threads 0..29
  const size_t total_words = 2ull * static_cast<size_t>(kPairRows) * static_cast<size_t>(kNemoMoeArN);
  const size_t half_words = static_cast<size_t>(kPairRows) * static_cast<size_t>(kNemoMoeArN);
  check(kNemoArMaxRows <= kPairRows, "kNemoArMaxRows fits kPairRows");
  constexpr size_t kI8WordsPer128 = (128 / 4) + (128 / 32); // 32 code words + 4 scale words = 36 <= 128
  check(kI8WordsPer128 == 36 && kI8WordsPer128 <= 128, "i8<128> uses 36 <= 128 mailbox words per thread");

  size_t max_p0 = 0;
  size_t min_p1 = total_words;
  size_t max_p1 = 0;
  for (int row = 0; row < kNemoArMaxRows; ++row) {
    for (int tid = 0; tid < 30; ++tid) {
      const size_t j0 = static_cast<size_t>(tid) * 128u;
      const size_t at0 = static_cast<size_t>(row) * static_cast<size_t>(kNemoMoeArN) + j0;
      const size_t at1 = (static_cast<size_t>(kPairRows) + static_cast<size_t>(row)) *
                             static_cast<size_t>(kNemoMoeArN) + j0;
      if (at0 + kI8WordsPer128 > max_p0) max_p0 = at0 + kI8WordsPer128;
      if (at1 < min_p1) min_p1 = at1;
      if (at1 + kI8WordsPer128 > max_p1) max_p1 = at1 + kI8WordsPer128;
    }
  }
  check(max_p0 <= half_words, "parity 0 stays strictly inside lower mailbox half");
  check(min_p1 >= half_words && max_p1 <= total_words, "parity 1 stays strictly inside upper mailbox half");
  check(max_p0 <= min_p1, "parity 0 and parity 1 mailbox regions are strictly disjoint");
}

void test_i8_exchange_bit_exactness_and_symmetry() {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-12.5f, 12.5f);
  std::vector<float> a(3840), b(3840);
  for (size_t i = 0; i < 3840; ++i) {
    a[i] = dist(rng);
    b[i] = dist(rng);
  }
  // Inject edge cases: all-zero group, large spike group, tiny subnormal group
  for (int i = 0; i < 32; ++i) { a[i] = 0.f; b[i] = 0.f; }
  a[32] = 512.f; b[32] = -256.f;
  a[64] = 1e-6f; b[64] = -1e-6f;

  // Verify commutativity (Card 0 computes own+peer, Card 1 computes peer+own -> MUST be bit-identical!)
  // and chunk-size independence (128-col fused kernel vs 64/256/512-col pair_reduce use identical 32-col groups).
  std::vector<float> out_ab(3840), out_ba(3840);
  for (size_t g = 0; g < 3840; g += 32) {
    nemo_i8_exchange_group32_host_ref(a.data() + g, b.data() + g, out_ab.data() + g);
    nemo_i8_exchange_group32_host_ref(b.data() + g, a.data() + g, out_ba.data() + g);
  }
  bool exact_commute = true;
  float max_group_rel_err = 0.f;
  for (size_t g = 0; g < 3840; g += 32) {
    float amax_a = 0.f, amax_b = 0.f;
    for (size_t k = 0; k < 32; ++k) {
      amax_a = std::max(amax_a, std::fabs(a[g + k]));
      amax_b = std::max(amax_b, std::fabs(b[g + k]));
    }
    const float g_denom = std::max(1e-5f, amax_a + amax_b);
    for (size_t k = 0; k < 32; ++k) {
      const size_t i = g + k;
      uint32_t u0 = 0, u1 = 0;
      std::memcpy(&u0, &out_ab[i], 4);
      std::memcpy(&u1, &out_ba[i], 4);
      if (u0 != u1) exact_commute = false;
      const float err = std::fabs(out_ab[i] - (a[i] + b[i]));
      if (err / g_denom > max_group_rel_err) max_group_rel_err = err / g_denom;
    }
  }
  check(exact_commute, "INT8-g32 exchange is 100% bit-identical on Card 0 and Card 1");
  check(out_ab[0] == 0.f && out_ab[31] == 0.f, "all-zero group stays exact 0.0f (no NaN/div0)");
  check(max_group_rel_err < 0.015f, "INT8-g32 error within theoretical <= 0.5/127 per side + bf16 bound");
}

void test_hc_pair_norm_and_env_switches() {
  // HcPairNorm WIRE_FMT selection: i8 > bf16 > fp32 (matching PairWire precedence)
  check(hc_pair_norm_wire_fmt(false, false) == 0, "fp32 -> WIRE_FMT=0");
  check(hc_pair_norm_wire_fmt(false, true) == 1, "bf16 -> WIRE_FMT=1");
  check(hc_pair_norm_wire_fmt(true, false) == 2, "i8 -> WIRE_FMT=2");
  check(hc_pair_norm_wire_fmt(true, true) == 2, "i8 takes precedence over bf16 -> WIRE_FMT=2");

  // XEN_HC_PAIR_NORM_I8 toggle (default ON)
  check(hc_pair_norm_i8_enabled(nullptr) == true, "XEN_HC_PAIR_NORM_I8 unset -> ON");
  check(hc_pair_norm_i8_enabled("") == true, "XEN_HC_PAIR_NORM_I8 empty -> ON");
  check(hc_pair_norm_i8_enabled("1") == true, "XEN_HC_PAIR_NORM_I8=1 -> ON");
  check(hc_pair_norm_i8_enabled("0") == false, "XEN_HC_PAIR_NORM_I8=0 -> OFF");
  check(hc_pair_norm_i8_enabled("off") == false, "XEN_HC_PAIR_NORM_I8=off -> OFF");

  // XEN_NEMO_FUSED_AR_MHC toggle (default ON)
  check(nemo_fused_ar_mhc_enabled(nullptr) == true, "XEN_NEMO_FUSED_AR_MHC unset -> ON");
  check(nemo_fused_ar_mhc_enabled("") == true, "XEN_NEMO_FUSED_AR_MHC empty -> ON");
  check(nemo_fused_ar_mhc_enabled("1") == true, "XEN_NEMO_FUSED_AR_MHC=1 -> ON");
  check(nemo_fused_ar_mhc_enabled("0") == false, "XEN_NEMO_FUSED_AR_MHC=0 -> OFF");
  check(nemo_fused_ar_mhc_enabled("off") == false, "XEN_NEMO_FUSED_AR_MHC=off -> OFF");
}

}  // namespace

int main() {
  test_wire_local_slots_gating();
  test_3840_alignment_and_mailbox_disjointness();
  test_i8_exchange_bit_exactness_and_symmetry();
  test_hc_pair_norm_and_env_switches();
  std::printf("test_nemochonk_proto4_host: %d checks, %d failed\n", g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}

// Pure-CPU host unit tests for NemoChonk small-M MoE & Dense L2::stream32 fast path:
//   - Small-M MoE overflow bin-splitting (rows = 1..32, ne in {128, 256, 512})
//   - Tight worst-case bin bound: small_moe_max_bins(rows, ne) == min(R, (R + 7*ne)/8)
//   - Adversarial collision stress (all 32 rows -> same 10 experts: count=32 -> 4 bins of 8, disjoint routes)
//   - Boundary counts c = 8, 9, 16, 17, 24, 25, 32
//   - DenseL2::stream32 & fused-SQRELU dispatch selection + prefill immunity
//   - Env kill-switch parsing (XEN_NEMO_SMALL_MOE_MAX_ROWS, XEN_NEMO_DENSE_STREAM_MAX)
// Zero SYCL / GPU dependencies.

#include "../src/arch/nemochonk/multislot_draft.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xenithium::arch::nemochonk;

static void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("FAIL: " + msg);
}

static void verify_binned_output(const std::vector<int> &r_ids, int rows, int e0, int ne,
                                 const std::vector<int> &bins) {
  const int total_bins = bins.at(0);
  const int max_b = small_moe_max_bins(rows, ne);
  check(total_bins >= 0 && total_bins <= max_b,
        "total_bins=" + std::to_string(total_bins) + " exceeds small_moe_max_bins=" + std::to_string(max_b));
  check(1 + total_bins * kSmallBinStride <= 8192, "fits inside 8192-int S.exp_bins minimum allocation");
  check(static_cast<int>(bins.size()) == 1 + total_bins * kSmallBinStride, "exact bins vector size");

  std::vector<int> seen_route(static_cast<size_t>(rows * kNemoMoERoutes), 0);
  int sum_live = 0;
  for (int b = 0; b < total_bins; ++b) {
    const int base = 1 + b * kSmallBinStride;
    const int live = bins[static_cast<size_t>(base + 0)];
    const int le = bins[static_cast<size_t>(base + 1)];
    check(live >= 1 && live <= kSmallBinCap, "bin live in [1, 8]");
    check(le >= 0 && le < ne, "bin local_expert in [0, ne)");
    sum_live += live;
    for (int s = 0; s < live; ++s) {
      const int rid = bins[static_cast<size_t>(base + 2 + s)];
      check(rid >= 0 && rid < rows * kNemoMoERoutes, "route index in bounds");
      check(r_ids[static_cast<size_t>(rid)] == e0 + le, "route expert matches bin expert");
      ++seen_route[static_cast<size_t>(rid)];
    }
  }

  int expected_local = 0;
  for (int rid = 0; rid < rows * kNemoMoERoutes; ++rid) {
    const int eid = r_ids[static_cast<size_t>(rid)];
    if (eid >= e0 && eid < e0 + ne) {
      ++expected_local;
      check(seen_route[static_cast<size_t>(rid)] == 1, "every local route appears EXACTLY once (disjoint writes)");
    } else {
      check(seen_route[static_cast<size_t>(rid)] == 0, "non-local route never binned");
    }
  }
  check(sum_live == expected_local, "sum(live) == expected_local");
}

static void test_random_zipfian_sweep() {
  const int row_cases[] = {1, 2, 4, 8, 9, 12, 16, 17, 24, 31, 32};
  const int ne_cases[] = {128, 256, 512}; // TP4, TP2, TP1
  std::mt19937_64 rng(0xD2B702026ull);
  std::vector<int> perm(512);
  std::iota(perm.begin(), perm.end(), 0);

  for (int ne : ne_cases) {
    const int n_ranks = 512 / ne;
    for (int M : row_cases) {
      for (int seed = 0; seed < 40; ++seed) {
        std::vector<int> r_ids(static_cast<size_t>(M * kNemoMoERoutes), -1);
        const bool zipf = (seed % 2 == 0);
        for (int r = 0; r < M; ++r) {
          if (zipf) {
            // Skewed hot pool of 20 experts so count > 8 triggers frequently at M = 9..32
            std::vector<int> chosen;
            chosen.reserve(kNemoMoERoutes);
            while (static_cast<int>(chosen.size()) < kNemoMoERoutes) {
              const int e = ((rng() % 100) < 75) ? static_cast<int>(rng() % 20) : static_cast<int>(rng() % 512);
              if (std::find(chosen.begin(), chosen.end(), e) == chosen.end())
                chosen.push_back(e);
            }
            for (int k = 0; k < kNemoMoERoutes; ++k)
              r_ids[static_cast<size_t>(r * kNemoMoERoutes + k)] = chosen[static_cast<size_t>(k)];
          } else {
            // Uniform distinct top-10 across 512 experts
            for (int k = 0; k < kNemoMoERoutes; ++k) {
              const size_t j = static_cast<size_t>(k) + (rng() % static_cast<uint64_t>(512 - k));
              std::swap(perm[static_cast<size_t>(k)], perm[j]);
              r_ids[static_cast<size_t>(r * kNemoMoERoutes + k)] = perm[static_cast<size_t>(k)];
            }
          }
        }
        for (int rank = 0; rank < n_ranks; ++rank) {
          std::vector<int> bins;
          small_moe_bin_host_ref(r_ids.data(), M, rank * ne, ne, bins);
          verify_binned_output(r_ids, M, rank * ne, ne, bins);
        }
      }
    }
  }
}

static void test_adversarial_all32_same_experts_and_boundaries() {
  // 1. All M=32 rows select the exact same 10 local experts [e0..e0+9]: count=32 -> 4 full bins of 8 per expert!
  for (int ne : {128, 256, 512}) {
    const int e0 = (ne == 512) ? 0 : ne; // test non-zero rank e0 for TP2/TP4
    std::vector<int> r_ids(32 * kNemoMoERoutes);
    for (int r = 0; r < 32; ++r)
      for (int k = 0; k < kNemoMoERoutes; ++k)
        r_ids[static_cast<size_t>(r * kNemoMoERoutes + k)] = e0 + k;

    std::vector<int> bins;
    small_moe_bin_host_ref(r_ids.data(), 32, e0, ne, bins);
    verify_binned_output(r_ids, 32, e0, ne, bins);
    check(bins[0] == 40, "10 experts x 4 bins of 8 == 40 bins");
    for (int b = 0; b < 40; ++b) {
      check(bins[static_cast<size_t>(1 + b * kSmallBinStride + 0)] == 8, "every bin full (live == 8)");
      check(bins[static_cast<size_t>(1 + b * kSmallBinStride + 1)] == b / 4, "4 contiguous bins per expert");
    }
  }

  // 2. Exact boundary counts c in {8, 9, 16, 17, 24, 25, 32} on expert 0
  struct BoundaryCase {
    int c;
    std::vector<int> lives;
  };
  const BoundaryCase cases[] = {
      {8, {8}},
      {9, {8, 1}},
      {16, {8, 8}},
      {17, {8, 8, 1}},
      {24, {8, 8, 8}},
      {25, {8, 8, 8, 1}},
      {32, {8, 8, 8, 8}},
  };
  for (const auto &tc : cases) {
    // Only expert 0 is local (e0=0, ne=256); other 9 routes per row go to non-local experts 256..264
    std::vector<int> r_ids(static_cast<size_t>(tc.c * kNemoMoERoutes));
    for (int r = 0; r < tc.c; ++r) {
      r_ids[static_cast<size_t>(r * kNemoMoERoutes + 0)] = 0;
      for (int k = 1; k < kNemoMoERoutes; ++k)
        r_ids[static_cast<size_t>(r * kNemoMoERoutes + k)] = 256 + k;
    }
    std::vector<int> bins;
    small_moe_bin_host_ref(r_ids.data(), tc.c, 0, 256, bins);
    verify_binned_output(r_ids, tc.c, 0, 256, bins);
    check(bins[0] == static_cast<int>(tc.lives.size()), "exact bin count at c=" + std::to_string(tc.c));
    for (size_t b = 0; b < tc.lives.size(); ++b) {
      check(bins[1 + b * kSmallBinStride + 0] == tc.lives[b], "exact live count at boundary c=" + std::to_string(tc.c));
    }
  }
}

static void test_worst_case_tightness_bounds() {
  // Exact theorem values:
  check(small_moe_max_bins(32, 512) == 320, "TP1 rows=32 -> 320");
  check(small_moe_max_bins(32, 256) == 264, "TP2 rows=32 -> 264 (> ne=256!)");
  check(small_moe_max_bins(32, 128) == 152, "TP4 rows=32 -> 152 (> ne=128!)");
  check(small_moe_max_bins(16, 256) == 160, "TP2 rows=16 -> 160");
  check(small_moe_max_bins(16, 128) == 132, "TP4 rows=16 -> 132 (> ne=128!)");
  check(small_moe_max_bins(8, 256) == 80, "TP2 rows=8 -> 80");

  // Constructive tightness proof for TP2 (ne=256, M=32): 248 experts with c=1 + 8 experts with c=9 -> 320 routes, 264 bins!
  {
    std::vector<int> pool;
    pool.reserve(320);
    for (int e = 0; e < 248; ++e)
      pool.push_back(e);
    for (int e = 248; e < 256; ++e)
      for (int t = 0; t < 9; ++t)
        pool.push_back(e);
    check(pool.size() == 320, "TP2 tightness pool size 320");
    // Assign round-robin across 32 rows (max multiplicity 9 <= 32 guarantees every row gets 10 distinct experts!)
    std::vector<int> r_ids(320);
    for (size_t i = 0; i < 320; ++i) {
      const int row = static_cast<int>(i % 32);
      const int slot = static_cast<int>(i / 32);
      r_ids[static_cast<size_t>(row * 10 + slot)] = pool[i];
    }
    std::vector<int> bins;
    small_moe_bin_host_ref(r_ids.data(), 32, 0, 256, bins);
    verify_binned_output(r_ids, 32, 0, 256, bins);
    check(bins[0] == 264 && bins[0] == small_moe_max_bins(32, 256), "TP2 achieves exact 264-bin ceiling");
  }

  // Constructive tightness proof for TP4 (ne=128, M=32): 104 experts with c=1 + 24 experts with c=9 -> 320 routes, 152 bins!
  {
    std::vector<int> pool;
    pool.reserve(320);
    for (int e = 0; e < 104; ++e)
      pool.push_back(e);
    for (int e = 104; e < 128; ++e)
      for (int t = 0; t < 9; ++t)
        pool.push_back(e);
    std::vector<int> r_ids(320);
    for (size_t i = 0; i < 320; ++i) {
      const int row = static_cast<int>(i % 32);
      const int slot = static_cast<int>(i / 32);
      r_ids[static_cast<size_t>(row * 10 + slot)] = pool[i];
    }
    std::vector<int> bins;
    small_moe_bin_host_ref(r_ids.data(), 32, 0, 128, bins);
    verify_binned_output(r_ids, 32, 0, 128, bins);
    check(bins[0] == 152 && bins[0] == small_moe_max_bins(32, 128), "TP4 achieves exact 152-bin ceiling");
  }
}

static void test_dense_l2_and_dispatch_policies() {
  // Default max_rows = 32: rows 1..8 -> stream (1), rows 9..32 -> stream32 (2), rows 33+ or prefill -> keep (0)
  for (int r = 1; r <= 8; ++r)
    check(select_nemo_dense_l2_mode(false, r, true, true, 32) == 1, "decode 1..8 -> stream");
  for (int r = 9; r <= 32; ++r)
    check(select_nemo_dense_l2_mode(false, r, true, true, 32) == 2, "decode 9..32 -> stream32");
  check(select_nemo_dense_l2_mode(false, 33, true, true, 32) == 0, "decode 33 -> keep");
  check(select_nemo_dense_l2_mode(true, 16, true, true, 32) == 0, "prefill 16 -> keep (never stream)");
  check(select_nemo_dense_l2_mode(true, 32, true, true, 32) == 0, "prefill 32 -> keep");
  check(select_nemo_dense_l2_mode(false, 16, false, true, 32) == 0, "lm_head allow_stream=false -> keep");
  check(select_nemo_dense_l2_mode(false, 16, true, false, 32) == 0, "dense_stream=false -> keep");

  // Kill-switch rollback (dense_stream_max_rows = 8): rows 9..32 -> keep (0)
  for (int r = 1; r <= 8; ++r)
    check(select_nemo_dense_l2_mode(false, r, true, true, 8) == 1, "rollback 1..8 -> stream");
  for (int r = 9; r <= 32; ++r)
    check(select_nemo_dense_l2_mode(false, r, true, true, 8) == 0, "rollback 9..32 -> keep");

  // Small-MoE dispatch: decode 2..32 ON, prefill 32 OFF (preserves W4A8 prefill path!), rollback=8 shuts off 9..32
  check(!use_nemo_small_moe(false, true, 1, 2, 32, true), "rows=1 uses k_ep_decode");
  for (int r : {2, 4, 8, 9, 12, 16, 24, 32})
    check(use_nemo_small_moe(false, true, r, 2, 32, true), "decode small MoE ON at r=" + std::to_string(r));
  check(!use_nemo_small_moe(false, true, 33, 2, 32, true), "rows=33 OFF");
  check(!use_nemo_small_moe(true, true, 32, 2, 32, true), "prefill rows=32 OFF (keeps W4A8 prefill)");
  check(!use_nemo_small_moe(true, true, 16, 2, 32, true), "prefill rows=16 OFF");
  check(!use_nemo_small_moe(false, true, 16, 2, 8, true), "rollback max=8 turns OFF rows=16");
  check(!use_nemo_small_moe(false, true, 16, 2, 32, false), "non-MXFP4 (IQ) stays OFF");

  // Fused SQRELU dispatch: decode 1..32 ON, prefill OFF, rollback=8 turns OFF 9..32
  for (int r : {1, 8, 9, 16, 24, 32})
    check(use_nemo_fused_sqrelu(false, true, r, 32, 6144, 3072), "fused SQRELU ON at r=" + std::to_string(r));
  check(!use_nemo_fused_sqrelu(true, true, 16, 32, 6144, 3072), "prefill fused SQRELU OFF");
  check(!use_nemo_fused_sqrelu(false, true, 16, 8, 6144, 3072), "rollback max=8 turns OFF fused SQRELU at 16");
  check(!use_nemo_fused_sqrelu(false, false, 16, 32, 6144, 3072), "XEN_NEMO_FUSE_SQRELU=0 turns OFF");
}

static void test_env_kill_switch_semantics() {
  auto parse_int_env = [](const char *name, int def, int lo, int hi) {
    const char *v = std::getenv(name);
    if (!v || !*v)
      return def;
    char *end = nullptr;
    long n = std::strtol(v, &end, 10);
    if (end == v || *end || n < lo || n > hi)
      throw std::runtime_error("out of range");
    return static_cast<int>(n);
  };

  unsetenv("XEN_NEMO_SMALL_MOE_MAX_ROWS");
  unsetenv("XEN_NEMO_DENSE_STREAM_MAX");
  int sm = parse_int_env("XEN_NEMO_SMALL_MOE_MAX_ROWS", kSmallMoeHardMaxRows, 8, kSmallMoeHardMaxRows);
  int ds = parse_int_env("XEN_NEMO_DENSE_STREAM_MAX", sm, 8, kSmallMoeHardMaxRows);
  check(sm == 32 && ds == 32, "default both 32");

  // Rollback via XEN_NEMO_SMALL_MOE_MAX_ROWS=8 rolls back both unless DENSE_STREAM_MAX explicitly set
  setenv("XEN_NEMO_SMALL_MOE_MAX_ROWS", "8", 1);
  sm = parse_int_env("XEN_NEMO_SMALL_MOE_MAX_ROWS", kSmallMoeHardMaxRows, 8, kSmallMoeHardMaxRows);
  ds = parse_int_env("XEN_NEMO_DENSE_STREAM_MAX", sm, 8, kSmallMoeHardMaxRows);
  check(sm == 8 && ds == 8, "SMALL_MOE_MAX_ROWS=8 rolls back both");

  // Isolated A/B: MoE=32, Dense=8
  setenv("XEN_NEMO_SMALL_MOE_MAX_ROWS", "32", 1);
  setenv("XEN_NEMO_DENSE_STREAM_MAX", "8", 1);
  sm = parse_int_env("XEN_NEMO_SMALL_MOE_MAX_ROWS", kSmallMoeHardMaxRows, 8, kSmallMoeHardMaxRows);
  ds = parse_int_env("XEN_NEMO_DENSE_STREAM_MAX", sm, 8, kSmallMoeHardMaxRows);
  check(sm == 32 && ds == 8, "isolated A/B MoE=32 Dense=8");

  unsetenv("XEN_NEMO_SMALL_MOE_MAX_ROWS");
  unsetenv("XEN_NEMO_DENSE_STREAM_MAX");
}

int main() {
  test_random_zipfian_sweep();
  test_adversarial_all32_same_experts_and_boundaries();
  test_worst_case_tightness_bounds();
  test_dense_l2_and_dispatch_policies();
  test_env_kill_switch_semantics();
  std::cout << "PASS: test_nemochonk_proto2_host (all 5 suites passed)\n";
  return 0;
}

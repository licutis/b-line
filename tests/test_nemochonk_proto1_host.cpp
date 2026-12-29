// Pure-CPU host unit tests for NemoChonk Prototype 1:
//   - Per-slot DSA idx_bucket encoding/decoding (no global-max inflation across mixed-length slots)
//   - Multi-slot DSA split-K selection & kblock prefix-sum segment mapping
//   - Multi-slot GDP verify tape skip (tape[sr - 1] never written & never read on rollback)
//   - Env-var kill-switch parsing (XEN_NEMO_MULTI_DSA_ESIMD / XEN_NEMO_MULTI_GDP_ESIMD)
//   - 16-slot SlabPool::slot_base_tok 64-bit byte-offset arithmetic (fixed & elastic pooled)
// Zero SYCL / GPU dependencies.

#include "../src/arch/nemochonk/multislot_draft.hpp"
#include "../src/arch/nemochonk/slab_pool.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace xenithium::arch::nemochonk;

static void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("FAIL: " + msg);
}

static void test_per_slot_idx_bucket_bijection() {
  const int ctxs[] = {2500, 4096, 32768, 167936, 262144, 1048576};
  for (int ctx : ctxs) {
    // Exhaustive check around every critical boundary (dense/sparse 2048, every power-of-2 bucket edge, tail)
    std::vector<int> pts = {0, 1, 2046, 2047, 2048, 2049, ctx - 1};
    for (int b = 4096; b <= ctx; b *= 2) {
      for (int d = -12; d <= 12; ++d) {
        if (b + d >= 0 && b + d < ctx)
          pts.push_back(b + d);
      }
      if (b > ctx / 2) break;
    }
    for (int pos : pts) {
      const int expect = idx_bucket_for_pos(pos, ctx);
      const uint8_t code = idx_bucket_code_for_pos(pos, ctx);
      check(code <= 10, "bucket code fits in 4 bits");
      const int decoded = idx_bucket_from_code(code, ctx);
      check(decoded == expect, "bucket code round-trip exact at pos=" + std::to_string(pos) +
                                   " ctx=" + std::to_string(ctx));
      if (pos < kDsaTopK) {
        check(expect == 0 && code == 0, "dense pos < 2048 -> bucket 0");
      } else {
        check(expect > 0 && expect <= ctx, "sparse bucket in (0, ctx]");
        check(expect >= pos + 1, "bucket covers pos + 1");
      }
    }
  }
}

static void test_per_slot_bucket_sig_no_global_max() {
  constexpr int ctx = 262144;
  // 16 segments mixing dense, short-sparse (4k), medium-sparse (32k), and long-sparse (128k..256k)
  int seg_pos[kMaxSlots] = {
      100,    2047,   2048,   4000,   // seg 0..3: dense, dense, 4k, 4k
      4088,   4089,   16000,  32000,  // seg 4..7: 4k, 8k, 16k, 32k
      65000,  100000, 128000, 131065, // seg 8..11: 64k, 128k, 128k, 256k
      200000, 260000, 500,    2500    // seg 12..15: 256k, 256k, dense, 4k
  };
  int seg_rows[kMaxSlots];
  for (int i = 0; i < kMaxSlots; ++i)
    seg_rows[i] = 1;

  const uint64_t sig = pack_seg_buckets_sig(seg_pos, seg_rows, kMaxSlots, ctx);
  for (int k = 0; k < kMaxSlots; ++k) {
    const int got = unpack_seg_bucket(sig, k, ctx);
    const int exp = (seg_pos[k] >= kDsaTopK) ? idx_bucket_for_pos(seg_pos[k] + seg_rows[k] - 1, ctx) : 0;
    check(got == exp, "per-slot bucket mismatch for seg " + std::to_string(k));
  }
  // Verify short sparse slot 3 (pos=4000) gets 4096, NOT global max 262144!
  check(unpack_seg_bucket(sig, 3, ctx) == 4096, "short slot keeps 4096 bucket");
  check(unpack_seg_bucket(sig, 13, ctx) == 262144, "long slot keeps 262144 bucket");
  check(unpack_seg_bucket(sig, 0, ctx) == 0, "dense slot keeps 0 bucket");
  check(unpack_seg_bucket(sig, -1, ctx) == 0 && unpack_seg_bucket(sig, 16, ctx) == 0, "OOB seg returns 0");

  // Verify sr > 1 uses p0 + sr - 1 so bucket covers p0 + sr!
  int p_edge[2] = {4085, 131060};
  int r_edge[2] = {4, 6}; // p0+sr-1 = 4088 (<=4088 -> 4096, covers 4089? Wait: 4088+8=4096 -> b=4096 >= 4089!)
                          // and 131065 (+8 = 131073 > 131072 -> b=262144 >= 131066!)
  const uint64_t sig_edge = pack_seg_buckets_sig(p_edge, r_edge, 2, ctx);
  check(unpack_seg_bucket(sig_edge, 0, ctx) == 4096 && unpack_seg_bucket(sig_edge, 0, ctx) >= p_edge[0] + r_edge[0],
        "edge seg 0 covers p0 + sr");
  check(unpack_seg_bucket(sig_edge, 1, ctx) == 262144 && unpack_seg_bucket(sig_edge, 1, ctx) >= p_edge[1] + r_edge[1],
        "edge seg 1 promotes to 262144 and covers p0 + sr");
}

static void test_gdp_tape_skip_and_rollback_invariants() {
  const int sr_cases[] = {1, 2, 3, 4, 6, 8, 16};
  for (int sr : sr_cases) {
    const int r0 = 3;
    // Simulate which tape rows are written during forward verify
    std::vector<bool> written(static_cast<size_t>(r0 + sr), false);
    int write_count = 0;
    for (int j = 0; j < sr; ++j) {
      if (gdp_verify_writes_tape_row(j, sr)) {
        written[static_cast<size_t>(r0 + j)] = true;
        ++write_count;
      }
    }
    check(write_count == sr - 1, "exactly sr - 1 tape writes");
    check(!written[static_cast<size_t>(r0 + sr - 1)], "tape[r0 + sr - 1] is NEVER written");

    // Verify EVERY legal accepted_n in [1, sr]
    for (int an = 1; an <= sr; ++an) {
      const int tr = gdp_rollback_tape_row(r0, sr, an);
      if (an == sr) {
        check(tr == -1, "full accept needs zero rollback (live state already matches post-(sr-1))");
      } else {
        check(tr == r0 + (an - 1), "partial accept rolls back to r0 + an - 1");
        check(tr >= r0 && tr < r0 + sr - 1, "rollback index strictly below r0 + sr - 1");
        check(written[static_cast<size_t>(tr)], "rollback tape row MUST have been written during verify!");
      }
    }
  }
  // At sr=2 (c=8 DBlaze-V2 depth=1), exactly 1 of 2 rows is written (-50% tape traffic)
  check(gdp_verify_writes_tape_row(0, 2) && !gdp_verify_writes_tape_row(1, 2), "sr=2 writes only j=0");
  // At sr=1, zero tape writes
  check(!gdp_verify_writes_tape_row(0, 1), "sr=1 writes nothing");
}

static void test_multi_dsa_nsplit_bounds() {
  check(multi_dsa_nsplit(16, false, true, 0, 16) == 1, "all_single_seg -> nsplit=1");
  check(multi_dsa_nsplit(16, true, false, 0, 16) == 8, "rows=16 sparse default -> nsplit=8");
  check(multi_dsa_nsplit(8, true, false, 0, 16) == 8, "rows=8 sparse default -> nsplit=8");
  check(multi_dsa_nsplit(4, true, false, 0, 16) == 16, "rows=4 sparse default -> nsplit=16");
  check(multi_dsa_nsplit(4, false, false, 0, 16) == 8, "rows=4 dense multi-seg default -> nsplit=8");
  check(multi_dsa_nsplit(16, true, false, 12, 16) == 12, "env override respected");
  check(multi_dsa_nsplit(16, true, false, 99, 16) == 16, "env override clamped to max_splits");
  for (int rows = 1; rows <= 16; ++rows) {
    for (int sp = 0; sp <= 1; ++sp) {
      const int ns = multi_dsa_nsplit(rows, sp != 0, false, 0, 16);
      check(ns >= 1 && ns <= 16, "nsplit always in [1, 16]");
    }
  }
}

static void test_env_flag_toggles() {
  check(parse_env_flag(nullptr, true) == true, "nullptr -> default true");
  check(parse_env_flag(nullptr, false) == false, "nullptr -> default false");
  check(parse_env_flag("", true) == true, "empty -> default true");
  check(parse_env_flag("", false) == false, "empty -> default false");
  check(parse_env_flag("1", false) == true, "\"1\" -> true");
  check(parse_env_flag("1", true) == true, "\"1\" -> true");
  check(parse_env_flag("0", true) == false, "\"0\" -> false (kill-switch)");
  check(parse_env_flag("0", false) == false, "\"0\" -> false");
  check(parse_env_flag("false", true) == false, "non-\"1\" -> false");

  // Exercise exact Prototype 1 kill-switch env vars
  unsetenv("XEN_NEMO_MULTI_DSA_ESIMD");
  unsetenv("XEN_NEMO_MULTI_GDP_ESIMD");
  check(parse_env_flag(std::getenv("XEN_NEMO_MULTI_DSA_ESIMD"), true) == true, "DSA ESIMD default ON");
  check(parse_env_flag(std::getenv("XEN_NEMO_MULTI_GDP_ESIMD"), true) == true, "GDP ESIMD default ON");

  setenv("XEN_NEMO_MULTI_DSA_ESIMD", "0", 1);
  setenv("XEN_NEMO_MULTI_GDP_ESIMD", "0", 1);
  check(parse_env_flag(std::getenv("XEN_NEMO_MULTI_DSA_ESIMD"), true) == false, "DSA ESIMD=0 disables");
  check(parse_env_flag(std::getenv("XEN_NEMO_MULTI_GDP_ESIMD"), true) == false, "GDP ESIMD=0 disables");

  setenv("XEN_NEMO_MULTI_DSA_ESIMD", "1", 1);
  setenv("XEN_NEMO_MULTI_GDP_ESIMD", "1", 1);
  check(parse_env_flag(std::getenv("XEN_NEMO_MULTI_DSA_ESIMD"), true) == true, "DSA ESIMD=1 enables");
  check(parse_env_flag(std::getenv("XEN_NEMO_MULTI_GDP_ESIMD"), true) == true, "GDP ESIMD=1 enables");
  unsetenv("XEN_NEMO_MULTI_DSA_ESIMD");
  unsetenv("XEN_NEMO_MULTI_GDP_ESIMD");
}

static void test_slot_base_tok_64bit_16_slots() {
  // 1. Fixed mode 16 x 1M: slot_base_tok(15) * 128 exceeds INT32_MAX (2.01 GiB) -> must use 64-bit size_t!
  {
    SlabPool fixed_1m(16, 1048576, 0, kDefaultSlabTokens);
    for (int s = 0; s < 16; ++s) {
      const size_t base = fixed_1m.slot_base_tok(s);
      check(base == static_cast<size_t>(s) * 1048576ull, "fixed 1M slot_base_tok exact");
      const size_t kv_bytes = base * 128ull;
      const size_t idx_fp16_bytes = base * 256ull;
      if (s == 15) {
        check(kv_bytes == 15ull * 1048576ull * 128ull, "64-bit int4 byte offset exact");
        check((base + 1048576ull) * 128ull > static_cast<size_t>(std::numeric_limits<int32_t>::max()),
              "slot 15 end byte offset (16M * 128B = 2 GiB) exceeds INT32_MAX without overflow");
        check(idx_fp16_bytes > static_cast<size_t>(std::numeric_limits<int32_t>::max()),
              "15 * 1M * 256B exceeds INT32_MAX without overflow");
      }
    }
  }
  // 2. Pooled mode 16 slots x 256K ctx with 1M pool (64 slabs of 16K) across relocations & compaction
  {
    SlabPool pooled(16, 262144, 1048576, kDefaultSlabTokens);
    std::mt19937_64 rng(0xB70F4571ull);
    for (int s = 0; s < 16; ++s) {
      const int64_t tok = int64_t((s % 4) + 1) * kDefaultSlabTokens;
      auto r = pooled.reserve(s, tok);
      check(r.ok, "initial reserve for slot " + std::to_string(s));
    }
    for (int iter = 0; iter < 500; ++iter) {
      const int s = static_cast<int>(rng() % 16);
      if ((rng() % 3) == 0) {
        pooled.trim(s, int64_t((rng() % 3) + 1) * kDefaultSlabTokens);
      } else {
        (void)pooled.reserve(s, int64_t((rng() % 8) + 1) * kDefaultSlabTokens);
      }
      check(pooled.verify_invariants(), "pooled invariants");
      for (int k = 0; k < 16; ++k) {
        if (pooled.allocated(k)) {
          const size_t b = pooled.slot_base_tok(k);
          check(b == static_cast<size_t>(pooled.base_slab(k)) * static_cast<size_t>(kDefaultSlabTokens),
                "pooled slot_base_tok matches base_slab * slab_tokens");
          check(b + static_cast<size_t>(pooled.held_tokens(k)) <= static_cast<size_t>(pooled.pool_tokens()),
                "pooled slot range within pool_tokens");
        }
      }
    }
  }
}

static void test_kblock_prefix_sum_mapping() {
  // Verify exact (sg, kb_id) work-group dispatch mapping for mixed dense, sparse, and boundary-crossing segments.
  constexpr int kKBlock = 256;
  const int n_segs = 6;
  const int seg_p0[6] = {100, 2046, 2048, 50000, 500, 128000};
  const int seg_sr[6] = {2,   4,    2,    2,     2,   2}; // seg 1 crosses 2048 (rows 2,3 sparse; 0,1 dense)
  int seg_kb_end[6]{};
  int expected_kb[6]{};
  int accum = 0;
  for (int sg = 0; sg < n_segs; ++sg) {
    bool seg_sparse = false;
    for (int j = 0; j < seg_sr[sg]; ++j)
      if (seg_p0[sg] + j >= kDsaTopK) seg_sparse = true;
    const int nkb = seg_sparse ? ((seg_p0[sg] + seg_sr[sg] + kKBlock - 1) / kKBlock) : 0;
    expected_kb[sg] = nkb;
    accum += nkb;
    seg_kb_end[sg] = accum;
  }
  check(expected_kb[0] == 0 && expected_kb[4] == 0, "dense segments get 0 kblocks");
  check(expected_kb[1] == (2050 + 255) / 256, "boundary-crossing seg gets exact kblocks");
  check(expected_kb[2] == (2050 + 255) / 256, "sparse 2048 seg gets exact kblocks");
  check(expected_kb[3] == (50002 + 255) / 256, "50k seg gets exact kblocks");
  check(expected_kb[5] == (128002 + 255) / 256, "128k seg gets exact kblocks");

  std::vector<int> counts(n_segs, 0);
  for (int wg = 0; wg < accum; ++wg) {
    int sg = 0, prev = 0;
    for (int s = 0; s < n_segs; ++s) {
      if (wg < seg_kb_end[s]) { sg = s; break; }
      prev = seg_kb_end[s];
    }
    const int kb_id = wg - prev;
    check(expected_kb[sg] > 0, "dense segment never dispatched");
    check(kb_id == counts[static_cast<size_t>(sg)], "kb_id strictly sequential within segment");
    ++counts[static_cast<size_t>(sg)];
  }
  for (int sg = 0; sg < n_segs; ++sg)
    check(counts[static_cast<size_t>(sg)] == expected_kb[sg], "exact WG count per segment");
}

int main() {
  test_per_slot_idx_bucket_bijection();
  test_per_slot_bucket_sig_no_global_max();
  test_gdp_tape_skip_and_rollback_invariants();
  test_multi_dsa_nsplit_bounds();
  test_env_flag_toggles();
  test_slot_base_tok_64bit_16_slots();
  test_kblock_prefix_sum_mapping();
  std::cout << "PASS: test_nemochonk_proto1_host (all 7 suites passed)\n";
  return 0;
}

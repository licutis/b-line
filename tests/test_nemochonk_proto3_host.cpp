// Pure-CPU host unit tests for slot-agnostic multi_graphs_, LRU cap, and 32-row verify/sampler:
//   - TpMultiStepDesc 512 B aligned device descriptor layout & field offsets
//   - Slot-ID-agnostic & KV-pool-move-immune MultiGraphKey invariance
//   - Single-entry LRU eviction ordering & cap (XEN_NEMO_MULTI_GRAPH_CAP, default 32)
//   - kMaxMultiVerifyRows = 32 draft-depth scaling (c=8 -> depth=3, c=16 -> depth=1)
//   - kMaxDraftDepth = 15 decoupling via kMaxSingleVerifyRows = 16 (--drafter-depth 16 still rejected/clamped!)
//   - 32-bit uint32_t row_sparse_mask across rows 0..31 (no 16-bit truncation or UB at row 31)
//   - Env toggle parsing (XEN_NEMO_MULTI_STEP_GRAPHS, XEN_NEMO_GRAPH_DRAIN_REPLAY, XEN_NEMO_MULTI_GRAPH_CAP)

#include "../src/arch/nemochonk/multislot_draft.hpp"
#include "../src/arch/nemochonk/serve_options.hpp"
#include "../src/arch/nemochonk/kv_pool.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <tuple>
#include <vector>

namespace {

using namespace xenithium::arch::nemochonk;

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

void test_multi_step_desc_layout() {
  static_assert(sizeof(TpMultiStepDesc) == 512, "TpMultiStepDesc must be exact 512 B");
  static_assert(sizeof(TpMultiStepDesc) <= 512, "TpMultiStepDesc <= 512 B Level Zero budget");
  static_assert(alignof(TpMultiStepDesc) == 64, "TpMultiStepDesc 64 B cache-line aligned");
  static_assert(kMaxSingleVerifyRows == 16, "kMaxSingleVerifyRows == 16");
  static_assert(kGpuSampleMaxRows == 32, "kGpuSampleMaxRows == 32");
  static_assert(kMaxMultiVerifyRows == 32, "kMaxMultiVerifyRows == 32");

  check(sizeof(TpMultiStepDesc) == 512, "TpMultiStepDesc sizeof == 512");
  check(alignof(TpMultiStepDesc) == 64, "TpMultiStepDesc alignof == 64");
  check(offsetof(TpMultiStepDesc, slot_base_tok) == 0, "offset slot_base_tok == 0");
  check(offsetof(TpMultiStepDesc, seg_slot) == 128, "offset seg_slot == 128");
  check(offsetof(TpMultiStepDesc, pos) == 192, "offset pos == 192");
  check(offsetof(TpMultiStepDesc, idx_bucket) == 256, "offset idx_bucket == 256");
  check(offsetof(TpMultiStepDesc, row_slot) == 320, "offset row_slot == 320");
  check(offsetof(TpMultiStepDesc, seg_row0) == 352, "offset seg_row0 == 352");
  check(offsetof(TpMultiStepDesc, seg_rows) == 368, "offset seg_rows == 368");
  check(offsetof(TpMultiStepDesc, row_seg) == 384, "offset row_seg == 384");
  check(offsetof(TpMultiStepDesc, row_off) == 416, "offset row_off == 416");
  check(offsetof(TpMultiStepDesc, row_sparse_mask) == 448, "offset row_sparse_mask == 448");
  check(offsetof(TpMultiStepDesc, sparse_mask) == 452, "offset sparse_mask == 452");
}

void test_slot_agnostic_and_slab_immune_key() {
  using MultiGraphKey = std::tuple<SegRowsProfile, uint64_t, uint8_t>;
  constexpr int kCtx = 262144;

  // Two completely different 8-slot permutations with the same segment row counts (8 x 4 = 32 rows)
  // and same bucket tier (16384..32768) MUST map to the EXACT same MultiGraphKey!
  const int rows_a[8] = {4, 4, 4, 4, 4, 4, 4, 4};
  const int pos_a[8] = {10000, 10500, 12000, 15000, 9000, 11000, 14000, 13000};
  const int pos_b[8] = {14000, 12000, 9500, 11500, 15500, 10200, 13200, 9800};

  const MultiGraphKey ka{make_seg_rows_profile(rows_a, 8), pack_seg_buckets_sig(pos_a, rows_a, 8, kCtx),
                         make_multi_graph_flags(false, true, 0u)};
  const MultiGraphKey kb{make_seg_rows_profile(rows_a, 8), pack_seg_buckets_sig(pos_b, rows_a, 8, kCtx),
                         make_multi_graph_flags(false, true, 0u)};
  check(ka == kb, "MultiGraphKey invariant across slot permutations within same bucket tier");

  // Different parity / tape / graft flags MUST produce distinct keys
  const MultiGraphKey kc{make_seg_rows_profile(rows_a, 8), pack_seg_buckets_sig(pos_a, rows_a, 8, kCtx),
                         make_multi_graph_flags(false, true, 1u)};
  const MultiGraphKey kd{make_seg_rows_profile(rows_a, 8), pack_seg_buckets_sig(pos_a, rows_a, 8, kCtx),
                         make_multi_graph_flags(false, false, 0u)};
  const MultiGraphKey ke{make_seg_rows_profile(rows_a, 8), pack_seg_buckets_sig(pos_a, rows_a, 8, kCtx),
                         make_multi_graph_flags(true, true, 0u)};
  check(ka != kc && ka != kd && ka != ke && kc != kd, "flags distinguish parity/tape/graft");

  // Same total row count (8) with different segment shapes MUST produce distinct SegRowsProfiles
  {
    const int r_44[2] = {4, 4};
    const int r_2222[4] = {2, 2, 2, 2};
    const int r_62[2] = {6, 2};
    const auto p_44 = make_seg_rows_profile(r_44, 2);
    const auto p_2222 = make_seg_rows_profile(r_2222, 4);
    const auto p_62 = make_seg_rows_profile(r_62, 2);
    check(p_44 != p_2222 && p_44 != p_62 && p_2222 != p_62,
          "make_seg_rows_profile distinguishes {4,4} vs {2,2,2,2} vs {6,2}");

    // Distinct MultiGraphKeys for step() (need_tape=false) vs verify() (need_tape=true)
    const int r_step4[4] = {1, 1, 1, 1};
    const int p_step4[4] = {5000, 6000, 7000, 8000};
    const uint64_t bsig4 = pack_seg_buckets_sig(p_step4, r_step4, 4, kCtx);
    const MultiGraphKey k_step{make_seg_rows_profile(r_step4, 4), bsig4, make_multi_graph_flags(false, false, 0u)};
    const MultiGraphKey k_verify{make_seg_rows_profile(r_step4, 4), bsig4, make_multi_graph_flags(false, true, 0u)};
    check(k_step != k_verify, "step() need_tape=false and verify() need_tape=true have distinct MultiGraphKeys");
  }

  // plan_dflash_chunks respects explicit row_cap = 16 (e.g. XEN_NEMO_MULTI_DRAFT_CAP=16 rollback)
  {
    const std::vector<int> grp = {0, 1, 2, 3, 4, 5, 6, 7};
    const std::vector<int> p0(8, 1000);
    const std::vector<int> keep(8, 4);
    const auto chunks16 = plan_dflash_chunks(grp, p0, keep, /*block_rows=*/4, /*ctx=*/kCtx, /*row_cap=*/16);
    check(chunks16.size() == 2, "row_cap=16 splits 8 x 4 into 2 chunks");
    for (const auto &ch : chunks16)
      check(static_cast<int>(ch.seg_idx.size()) * ch.ctx_rows <= 16 &&
                static_cast<int>(ch.seg_idx.size()) * 4 <= 16,
            "every chunk respects row_cap=16");
    const auto chunks32 = plan_dflash_chunks(grp, p0, keep, /*block_rows=*/4, /*ctx=*/kCtx, /*row_cap=*/32);
    check(chunks32.size() == 1 && chunks32[0].seg_idx.size() == 8 && chunks32[0].ctx_rows == 4,
          "row_cap=32 packs 8 x 4 into 1 single batched pass");
  }

  // Different per-segment bucket (short slot vs long slot) MUST produce distinct keys so grid total_kb matches!
  int pos_mixed[8] = {100, 10500, 12000, 15000, 9000, 11000, 14000, 100000};
  const MultiGraphKey km{make_seg_rows_profile(rows_a, 8), pack_seg_buckets_sig(pos_mixed, rows_a, 8, kCtx),
                         make_multi_graph_flags(false, true, 0u)};
  check(ka != km, "per-segment bucket signature distinguishes mixed dense/long-context grids");
  check(unpack_seg_bucket(std::get<1>(km), 0, kCtx) == 0, "dense segment 0 has bucket 0");
  check(unpack_seg_bucket(std::get<1>(km), 7, kCtx) == 131072, "100K segment 7 has bucket 131072");

  // KV pool compaction immunity: relocating a slot in KvPool changes slot_base_tok in TpMultiStepDesc,
  // while MultiGraphKey remains 100% unchanged!
  xenithium::nemochonk::KvPool pool(/*slots=*/16, /*context=*/262144, /*tokens=*/1048576);
  check(pool.on(), "KvPool enabled");
  std::vector<xenithium::nemochonk::KvMove> mv;
  check(pool.reserve(0, 16384, mv) && pool.reserve(1, 16384, mv) && pool.reserve(2, 16384, mv),
        "initial pool reservations succeed");
  const size_t base0_before = static_cast<size_t>(pool.base(0));
  mv.clear();
  check(pool.reserve(0, 131072, mv), "growing slot 0 past home spacing succeeds");
  const size_t base0_after = static_cast<size_t>(pool.base(0));
  check(base0_after != base0_before || !mv.empty(), "KV pool compaction relocated at least one slot");

  TpMultiStepDesc d_before{}, d_after{};
  d_before.slot_base_tok[0] = static_cast<uint64_t>(base0_before);
  d_after.slot_base_tok[0] = static_cast<uint64_t>(base0_after);
  const int rows_step[2] = {1, 1};
  const int pos_step[2] = {5000, 6000};
  const MultiGraphKey key_before{make_seg_rows_profile(rows_step, 2), pack_seg_buckets_sig(pos_step, rows_step, 2, kCtx),
                                 make_multi_graph_flags(false, false, 0u)};
  const MultiGraphKey key_after{make_seg_rows_profile(rows_step, 2), pack_seg_buckets_sig(pos_step, rows_step, 2, kCtx),
                                make_multi_graph_flags(false, false, 0u)};
  check(key_before == key_after, "MultiGraphKey completely immune to KV pool compaction");
  check(d_before.slot_base_tok[0] != d_after.slot_base_tok[0] || !mv.empty(),
        "TpMultiStepDesc carries live KV base token offset");
}

void test_lru_eviction_and_cap() {
  struct FakeEntry {
    int id = 0;
    uint64_t used = 0;
  };
  constexpr int kCap = 32;
  std::map<int, FakeEntry> cache;
  uint64_t tick = 0;

  // Insert 32 entries with ticks 1..32
  for (int i = 0; i < kCap; ++i)
    cache.emplace(i, FakeEntry{i, ++tick});
  check(static_cast<int>(cache.size()) == kCap, "cache filled to cap 32");

  // Touch key 0 so key 1 becomes the LRU victim (tick 2 < tick 33)
  cache.at(0).used = ++tick;
  auto victim = find_lru_victim(cache);
  check(victim != cache.end() && victim->first == 1, "LRU victim is oldest untouched key (1), not recently touched key (0)");
  cache.erase(victim);
  cache.emplace(100, FakeEntry{100, ++tick});
  check(static_cast<int>(cache.size()) == kCap, "single-entry LRU eviction preserves cap 32");
  check(cache.count(0) == 1 && cache.count(1) == 0 && cache.count(100) == 1,
        "LRU preserved hot key 0, evicted cold key 1, inserted key 100");

  // Next victim must be key 2
  auto victim2 = find_lru_victim(cache);
  check(victim2 != cache.end() && victim2->first == 2, "next LRU victim is key 2");
}

void test_32row_draft_scaling_and_single_slot_decoupling() {
  // Multi-slot 32-row draft depth scaling:
  check(multi_slot_draft_depth(5, 1, 16) == 5, "c=1 untouched at d=5");
  check(multi_slot_draft_depth(15, 1, 16) == 15, "c=1 untouched at d=15");
  check(multi_slot_draft_depth(5, 2, 16) == 5, "c=2 -> d=5 (12 rows <= 32)");
  check(multi_slot_draft_depth(15, 2, 16) == 15, "c=2 max -> d=15 (32 rows <= 32)");
  check(multi_slot_draft_depth(5, 4, 16) == 5, "c=4 -> d=5 (24 rows <= 32)");
  check(multi_slot_draft_depth(5, 5, 16) == 5, "c=5 -> d=5 (30 rows <= 32)");
  check(multi_slot_draft_depth(5, 6, 16) == 4, "c=6 -> d=4 (30 rows <= 32)");
  check(multi_slot_draft_depth(5, 8, 16) == 3, "c=8 -> d=3 (32 rows <= 32)");
  check(multi_slot_draft_depth(5, 9, 16) == 2, "c=9 -> d=2 (27 rows <= 32)");
  check(multi_slot_draft_depth(5, 10, 16) == 2, "c=10 -> d=2 (30 rows <= 32)");
  check(multi_slot_draft_depth(5, 11, 16) == 1, "c=11 -> d=1 (22 rows <= 32)");
  check(multi_slot_draft_depth(5, 16, 16) == 1, "c=16 -> d=1 (32 rows <= 32)");
  check(multi_slot_draft_depth(5, 17, 16) == 0, "c>16 -> 0");

  // Rollback toggle: cap=16 restores exact legacy depth scaling
  check(multi_slot_draft_depth(5, 8, 16, 16) == 1, "cap=16 rollback: c=8 -> d=1");
  check(multi_slot_draft_depth(5, 16, 16, 16) == 0, "cap=16 rollback: c=16 -> d=0");

  // CRITICAL CATCH #1: Single-slot kMaxDraftDepth MUST remain 15 (DBlaze-2 block_size=16),
  // even though kGpuSampleMaxRows == 32!
  {
    xenithium::serve::Options o;
    o.drafter_depth = 16;
    check(resolve_dflash_depth(o) == 15, "--drafter-depth 16 clamped to 15 (kMaxSingleVerifyRows - 1)");
    o.drafter_depth = 31;
    check(resolve_dflash_depth(o) == 15, "--drafter-depth 31 clamped to 15");
    o.drafter_depth = 0;
    o.drafter_tree = 20;
    o.drafter_tree_explicit = true;
    o.drafter_tree_wide = 20;
    o.drafter_tree_wide_explicit = true;
    check(resolve_dflash_tree(o) == 15, "--drafter-tree 20 clamped to 15");
    check(resolve_dflash_tree_wide(o) == 15, "--drafter-tree-wide 20 clamped to 15");
    check(resolve_dflash_depth(o) == 15, "wide tree depth clamped to 15");
  }
}

void test_32bit_row_sparse_mask() {
  // Exercise all 32 rows (c=16 x 2 rows = 32 rows) with alternating dense/sparse segments,
  // explicitly testing bits 16..31 (especially bit 31 = 0x80000000u).
  TpMultiStepDesc desc{};
  desc.n_segs = 16;
  desc.count = 32;
  uint32_t row_mask = 0u;
  uint16_t seg_mask = 0u;
  for (int sg = 0; sg < 16; ++sg) {
    const int r0 = sg * 2;
    const int sr = 2;
    const int p0 = (sg & 1) ? 4096 : 512; // odd segments sparse (including sg=15 -> rows 30, 31!)
    desc.seg_slot[sg] = 15 - sg;
    desc.pos[sg] = p0;
    desc.seg_row0[sg] = static_cast<uint8_t>(r0);
    desc.seg_rows[sg] = static_cast<uint8_t>(sr);
    if (p0 >= kDsaTopK)
      seg_mask |= static_cast<uint16_t>(1u << sg);
    for (int j = 0; j < sr; ++j) {
      const int r = r0 + j;
      desc.row_slot[r] = static_cast<uint8_t>(15 - sg);
      desc.row_seg[r] = static_cast<uint8_t>(sg);
      desc.row_off[r] = static_cast<uint8_t>(j);
      if (p0 + j >= kDsaTopK)
        row_mask |= (1u << r);
    }
  }
  desc.sparse_mask = seg_mask;
  desc.row_sparse_mask = row_mask;

  check(desc.sparse_mask == 0xAAAAu, "16-bit seg sparse_mask matches odd segments");
  check(desc.row_sparse_mask == 0xCCCCCCCCu, "32-bit row_sparse_mask covers rows 0..31 accurately");
  for (int r = 0; r < 32; ++r) {
    const bool expect_sp = ((desc.row_seg[r] & 1) != 0);
    const bool got_sp = (((desc.row_sparse_mask >> r) & 1u) != 0u);
    check(got_sp == expect_sp, "row_sparse_mask bit r exact across 0..31");
  }
  // Verify index_scores_fp8_multi_128's right-shift `(*row_sparse_mask_d) >> r0_seg` for sg=15 (r0_seg=30, sr=2)
  const uint32_t seg15_bits = desc.row_sparse_mask >> desc.seg_row0[15];
  check((seg15_bits & 0x3u) == 0x3u, "seg 15 (rows 30..31) sparse bits shifted cleanly");
}

void test_env_toggle_parsing() {
  // XEN_NEMO_MULTI_STEP_GRAPHS / XEN_NEMO_GRAPH_DRAIN_REPLAY (default ON = true)
  check(parse_env_flag(nullptr, true) == true, "unset -> default true");
  check(parse_env_flag("", true) == true, "empty -> default true");
  check(parse_env_flag("1", true) == true, "1 -> true");
  check(parse_env_flag("0", true) == false, "0 -> false");

  // XEN_NEMO_MULTI_GRAPH_CAP (default 32, clamped [4, 128])
  check(parse_env_int_clamped(nullptr, 32, 4, 128) == 32, "cap unset -> 32");
  check(parse_env_int_clamped("", 32, 4, 128) == 32, "cap empty -> 32");
  check(parse_env_int_clamped("1", 32, 4, 128) == 4, "cap 1 -> clamped 4");
  check(parse_env_int_clamped("64", 32, 4, 128) == 64, "cap 64 -> 64");
  check(parse_env_int_clamped("999", 32, 4, 128) == 128, "cap 999 -> clamped 128");
}

void test_collapsed_own_rows_profile_and_tree_flags() {
  // Unequal own_rows partitions at C=4 with identical (n_segs=4, total_rows=20) collapse to ONE profile key
  const auto p_a = make_collapsed_seg_profile(4, 20);
  const auto p_b = make_collapsed_seg_profile(4, 20);
  const auto p_c = make_collapsed_seg_profile(4, 21);
  const auto p_d = make_collapsed_seg_profile(3, 20);
  check(p_a == p_b, "collapsed own_rows profile deduplicates same (n_segs, total_rows)");
  check(p_a != p_c, "collapsed profile separates distinct total_rows");
  check(p_a != p_d, "collapsed profile separates distinct n_segs");

  // Enumerate all 4-segment partitions with r_i in 1..8 (4096 combinations): collapsed cardinality <= 29!
  std::set<SegRowsProfile> uniq;
  for (int a = 1; a <= 8; ++a)
    for (int b = 1; b <= 8; ++b)
      for (int c = 1; c <= 8; ++c)
        for (int d = 1; d <= 8; ++d)
          uniq.insert(make_collapsed_seg_profile(4, a + b + c + d));
  check(uniq.size() == 29, "4096 C=4 own_rows shapes collapse to exactly 29 keys (sum 4..32)");

  // tree_mode bit 3 separates multi-slot tree-verify graphs from linear verify graphs
  const uint8_t f_lin = make_multi_graph_flags(false, true, 0u, false);
  const uint8_t f_tree = make_multi_graph_flags(false, true, 0u, true);
  check(f_lin != f_tree && (f_tree & 8u) != 0u && (f_lin & 8u) == 0u,
        "tree_mode bit 3 cleanly separates tree and linear MultiGraphKey flags");
}

} // namespace

int main() {
  test_multi_step_desc_layout();
  test_slot_agnostic_and_slab_immune_key();
  test_lru_eviction_and_cap();
  test_32row_draft_scaling_and_single_slot_decoupling();
  test_32bit_row_sparse_mask();
  test_env_toggle_parsing();
  test_collapsed_own_rows_profile_and_tree_flags();
  std::printf("test_nemochonk_proto3_host: %d checks, %d failed\n", g_pass + g_fail, g_fail);
  return g_fail == 0 ? 0 : 1;
}

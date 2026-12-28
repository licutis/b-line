// Pure-CPU unit, randomized fuzz, and BatchEngine integration tests for NemoChonk Option 2B:
// Contiguous Elastic 16K Slab KV Pool + kMaxSlots 8 -> 16.
// Zero SYCL / GPU dependencies.

#include "../src/arch/nemochonk/multislot_draft.hpp"
#include "../src/arch/nemochonk/serve_options.hpp"
#include "../src/arch/nemochonk/slab_pool.hpp"
#include "xenithium/arch/nemochonk/arch.hpp"
#include "xenithium/core/batch_engine.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace xenithium;
using namespace xenithium::arch::nemochonk;

static void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("FAIL: " + msg);
}

// Helper: assert every SlabMove in `moves` is strictly non-overlapping and replay into a flat word buffer.
static void replay_moves_non_overlapping(const std::vector<SlabMove> &moves, uint32_t invalidated_slots,
                                         int pool_slabs, int words_per_slab, std::vector<uint64_t> &gpu_buf) {
  for (const auto &mv : moves) {
    check(mv.count_slabs > 0, "move count_slabs > 0");
    check(mv.src_slab >= 0 && mv.src_slab + mv.count_slabs <= pool_slabs, "move src bounds");
    check(mv.dst_slab >= 0 && mv.dst_slab + mv.count_slabs <= pool_slabs, "move dst bounds");
    check(mv.owner_slot >= 0 && mv.owner_slot < kMaxSlots, "move owner_slot bounds");
    check(mv.dst_slab + mv.count_slabs <= mv.src_slab || mv.src_slab + mv.count_slabs <= mv.dst_slab,
          "SlabMove MUST be strictly non-overlapping");
    check(((invalidated_slots >> mv.owner_slot) & 1u) != 0,
          "owner_slot bit must be set in invalidated_slots");
    std::memcpy(gpu_buf.data() + size_t(mv.dst_slab) * size_t(words_per_slab),
                gpu_buf.data() + size_t(mv.src_slab) * size_t(words_per_slab),
                size_t(mv.count_slabs) * size_t(words_per_slab) * sizeof(uint64_t));
  }
}

// ---------- 4.1 Deterministic Unit Tests (1..11) ----------

// 1. FixedModeIdentity
static void test_fixed_mode_identity() {
  SlabPool pool(16, 262144, 0, kDefaultSlabTokens);
  check(!pool.enabled(), "fixed mode enabled == false");
  check(pool.pool_tokens() == 0, "fixed mode pool_tokens == 0");
  check(pool.free_tokens() == 0, "fixed mode free_tokens == 0");
  check(pool.pool_slabs() == 0 && pool.free_slabs() == 0, "fixed mode slabs == 0");
  check(pool.verify_invariants(), "fixed mode invariants");

  for (int s = 0; s < 16; ++s) {
    check(pool.held_tokens(s) == 0, "fixed mode held_tokens == 0");
    check(pool.slot_base_tok(s) == size_t(s) * 262144, "fixed mode slot_base_tok == s * ctx");
    auto r = pool.reserve(s, 100000);
    check(r.ok && r.moves.empty() && r.invalidated_slots == 0, "fixed mode reserve no-op");
    check(pool.trim(s, 1000) == 0, "fixed mode trim no-op");
    check(pool.release(s) == 0, "fixed mode release no-op");
    check(pool.slot_base_tok(s) == size_t(s) * 262144, "fixed mode slot_base_tok unchanged");
  }
  check(pool.verify_invariants(), "fixed mode invariants after ops");
}

// 2. PoolRoundingAndBounds
static void test_pool_rounding_and_bounds() {
  SlabPool pool(16, 32768, 50000, kDefaultSlabTokens);
  check(pool.enabled(), "pooled mode enabled");
  check(pool.pool_slabs() == 3, "50000 / 16384 == 3 slabs");
  check(pool.pool_tokens() == 49152, "3 * 16384 == 49152");
  check(pool.free_tokens() == 49152, "initial free_tokens == 49152");
  check(pool.slot_max_slabs() == 2, "ceil(32768 / 16384) == 2");
  check(pool.verify_invariants(), "invariants");

  // Reject pool_slabs < ceil(ctx / slab_tokens)
  bool threw = false;
  try {
    SlabPool bad(4, 65536, 49152, kDefaultSlabTokens); // needs 4 slabs, pool only has 3
    (void)bad;
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  check(threw, "reject pool_slabs < ceil(ctx / slab_tokens)");

  // reserve(slot, 0) is no-op
  auto r0 = pool.reserve(0, 0);
  check(r0.ok && r0.moves.empty() && r0.invalidated_slots == 0, "reserve 0 is ok no-op");
  check(!pool.allocated(0) && pool.free_slabs() == 3, "reserve 0 allocates nothing");

  // reserve(slot, ctx + 1) fails without mutating state
  auto r_over = pool.reserve(0, 32769);
  check(!r_over.ok && r_over.moves.empty() && r_over.invalidated_slots == 0, "reserve > ctx fails");
  check(!pool.allocated(0) && pool.free_slabs() == 3, "reserve > ctx mutates nothing");

  // Out-of-bounds slot fails
  auto r_bad = pool.reserve(16, 1000);
  check(!r_bad.ok && r_bad.moves.empty() && r_bad.invalidated_slots == 0, "reserve bad slot fails");

  // slot_base_tok throws if unallocated in pooled mode
  bool unalloc_threw = false;
  try {
    (void)pool.slot_base_tok(0);
  } catch (const std::logic_error &) {
    unalloc_threw = true;
  }
  check(unalloc_threw, "slot_base_tok throws on unallocated slot");
  check(pool.verify_invariants(), "invariants after bounds checks");
}

// 3. FastPathInPlaceGrowth
static void test_fast_path_in_place_growth() {
  SlabPool pool(4, 65536, 65536, kDefaultSlabTokens);
  auto r1 = pool.reserve(0, 1000);
  check(r1.ok && r1.moves.empty() && r1.invalidated_slots == (1u << 0), "initial alloc at [0,1)");
  check(pool.base_slab(0) == 0 && pool.num_slabs(0) == 1 && pool.slot_base_tok(0) == 0, "slot 0 at 0");

  auto r2 = pool.reserve(0, 16384);
  check(r2.ok && r2.moves.empty() && r2.invalidated_slots == 0, "Fast Path 1 no-op at slab boundary");
  check(pool.num_slabs(0) == 1 && pool.slot_base_tok(0) == 0, "slot 0 still 1 slab");

  auto r3 = pool.reserve(0, 32768);
  check(r3.ok && r3.moves.empty() && r3.invalidated_slots == 0, "Fast Path 2 in-place grow zero moves & zero inv");
  check(pool.base_slab(0) == 0 && pool.num_slabs(0) == 2 && pool.slot_base_tok(0) == 0, "slot 0 grown to [0,2)");
  check(pool.free_slabs() == 2 && pool.held_tokens(0) == 32768, "free/held exact");
  check(pool.verify_invariants(), "invariants");
}

// 4. FastPathHoleRelocate
static void test_fast_path_hole_relocate() {
  SlabPool pool(4, 65536, 5 * kDefaultSlabTokens, kDefaultSlabTokens);
  check(pool.reserve(0, 1000).ok, "slot 0 -> [0,1)");
  check(pool.reserve(1, 1000).ok, "slot 1 -> [1,2)");
  check(pool.base_slab(0) == 0 && pool.base_slab(1) == 1, "initial layout");

  auto r = pool.reserve(0, 2 * kDefaultSlabTokens);
  check(r.ok, "hole relocate ok");
  check(r.moves.size() == 1, "1 move");
  check(r.moves[0].src_slab == 0 && r.moves[0].dst_slab == 2 && r.moves[0].count_slabs == 1 && r.moves[0].owner_slot == 0,
        "exact move {0->2, len=1, owner=0}");
  check(r.invalidated_slots == (1u << 0), "only slot 0 invalidated");
  check(pool.base_slab(0) == 2 && pool.num_slabs(0) == 2, "slot 0 now at [2,4)");
  check(pool.base_slab(1) == 1 && pool.num_slabs(1) == 1, "slot 1 untouched at [1,2)");
  check(pool.free_slabs() == 2, "2 free slabs ([0,1) and [4,5))");
  check(pool.verify_invariants(), "invariants");
}

// 5. SlowPathLeftShiftOverlap
static void test_slow_path_left_shift_overlap() {
  constexpr int kPoolSlabs = 6;
  constexpr int kWords = 8;
  // Direct chunk verification + live SlabPool trigger
  std::vector<SlabMove> direct;
  emit_left_shift(2, 0, 4, 0, direct);
  check(direct.size() == 2, "left shift gap=2 len=4 -> 2 chunks");
  check(direct[0].src_slab == 2 && direct[0].dst_slab == 0 && direct[0].count_slabs == 2, "chunk 0");
  check(direct[1].src_slab == 4 && direct[1].dst_slab == 2 && direct[1].count_slabs == 2, "chunk 1");

  // Trigger through SlabPool: slot 1 occupies [0,2), slot 0 occupies [2,6), release slot 1 -> [0,2) free,
  // then slot 2 requests 2 slabs? Wait: [0,2) fits slot 2 directly! So make [0,1) free and [5,6) free?
  // Better: slot 1 at [0,2), slot 0 at [2,6); release slot 1; now [0,2) is free and slot 0 is at [2,6) (len 4).
  // Slot 0 requests 6 slabs (ctx = 6 * 16K): Fast Path 2 fails (2+6 > 6), Fast Path 3 fails (hole [0,2) len 2 < 6),
  // Slow Path 4b shifts slot 0 left from 2 -> 0 (gap=2, len=4)!
  SlabPool pool(4, 6 * kDefaultSlabTokens, kPoolSlabs * kDefaultSlabTokens, kDefaultSlabTokens);
  check(pool.reserve(1, 2 * kDefaultSlabTokens).ok, "slot 1 -> [0,2)");
  check(pool.reserve(0, 4 * kDefaultSlabTokens).ok, "slot 0 -> [2,6)");
  check(pool.release(1) == (1u << 1), "release slot 1 -> [0,2) free");

  std::vector<uint64_t> buf(kPoolSlabs * kWords, 0);
  std::vector<uint64_t> expect_s0(4 * kWords);
  for (int sl = 0; sl < 4; ++sl) {
    for (int w = 0; w < kWords; ++w) {
      const uint64_t val = 0xAA000000ull | (uint64_t(sl) << 8) | uint64_t(w);
      buf[size_t(2 + sl) * kWords + size_t(w)] = val;
      expect_s0[size_t(sl) * kWords + size_t(w)] = val;
    }
  }

  auto res = pool.reserve(0, 6 * kDefaultSlabTokens);
  check(res.ok, "left shift overlap reserve ok");
  check(res.moves.size() == 2, "exact 2 chunked moves");
  check(res.moves[0].src_slab == 2 && res.moves[0].dst_slab == 0 && res.moves[0].count_slabs == 2, "mv0");
  check(res.moves[1].src_slab == 4 && res.moves[1].dst_slab == 2 && res.moves[1].count_slabs == 2, "mv1");
  check(res.invalidated_slots == (1u << 0), "slot 0 invalidated");
  replay_moves_non_overlapping(res.moves, res.invalidated_slots, kPoolSlabs, kWords, buf);
  check(pool.base_slab(0) == 0 && pool.num_slabs(0) == 6, "slot 0 at [0,6)");
  for (size_t i = 0; i < expect_s0.size(); ++i)
    check(buf[i] == expect_s0[i], "left shift byte-exact");
  check(pool.verify_invariants(), "invariants");
}

// 6. SlowPathRightShiftOverlap
static void test_slow_path_right_shift_overlap() {
  constexpr int kWords = 8;
  // Direct primitive check
  std::vector<SlabMove> direct;
  emit_right_shift(0, 2, 4, 1, direct);
  check(direct.size() == 2, "right shift gap=2 len=4 -> 2 chunks");
  check(direct[0].src_slab == 2 && direct[0].dst_slab == 4 && direct[0].count_slabs == 2, "chunk 0");
  check(direct[1].src_slab == 0 && direct[1].dst_slab == 2 && direct[1].count_slabs == 2, "chunk 1");

  // Trigger through SlabPool: slot 0 at [0,1), slot 1 at [1,5) (len 4), [5,6) free.
  //Wait: for gap=2 on right shift, let pool_slabs = 7: slot 0 at [0,1), slot 1 at [1,5) (len 4), [5,7) free (gap=2).
  // Slot 0 requests 3 slabs -> Fast Path 2 blocked by slot 1; Fast Path 3 hole [5,7) len 2 < 3;
  // Slow Path 4b shifts slot 1 right from 1 -> 3 (gap=2, len=4)!
  SlabPool pool(4, 7 * kDefaultSlabTokens, 7 * kDefaultSlabTokens, kDefaultSlabTokens);
  check(pool.reserve(0, 1 * kDefaultSlabTokens).ok, "slot 0 -> [0,1)");
  check(pool.reserve(1, 4 * kDefaultSlabTokens).ok, "slot 1 -> [1,5)");

  std::vector<uint64_t> buf(7 * kWords, 0);
  std::vector<uint64_t> expect_s0(1 * kWords), expect_s1(4 * kWords);
  for (int w = 0; w < kWords; ++w) {
    buf[size_t(w)] = expect_s0[size_t(w)] = 0x1100ull | uint64_t(w);
  }
  for (int sl = 0; sl < 4; ++sl) {
    for (int w = 0; w < kWords; ++w) {
      const uint64_t val = 0xBB000000ull | (uint64_t(sl) << 8) | uint64_t(w);
      buf[size_t(1 + sl) * kWords + size_t(w)] = val;
      expect_s1[size_t(sl) * kWords + size_t(w)] = val;
    }
  }

  auto res = pool.reserve(0, 3 * kDefaultSlabTokens);
  check(res.ok, "right shift overlap reserve ok");
  check(res.moves.size() == 2, "exact 2 chunked moves");
  check(res.moves[0].src_slab == 3 && res.moves[0].dst_slab == 5 && res.moves[0].count_slabs == 2 && res.moves[0].owner_slot == 1, "mv0");
  check(res.moves[1].src_slab == 1 && res.moves[1].dst_slab == 3 && res.moves[1].count_slabs == 2 && res.moves[1].owner_slot == 1, "mv1");
  check(res.invalidated_slots == (1u << 1), "only slot 1 invalidated (slot 0 stayed at base 0)");
  replay_moves_non_overlapping(res.moves, res.invalidated_slots, 7, kWords, buf);
  check(pool.base_slab(0) == 0 && pool.num_slabs(0) == 3, "slot 0 at [0,3)");
  check(pool.base_slab(1) == 3 && pool.num_slabs(1) == 4, "slot 1 at [3,7)");
  for (size_t i = 0; i < expect_s0.size(); ++i)
    check(buf[i] == expect_s0[i], "slot 0 untouched");
  for (size_t i = 0; i < expect_s1.size(); ++i)
    check(buf[3 * kWords + i] == expect_s1[i], "slot 1 right-shifted byte-exact");
  check(pool.verify_invariants(), "invariants");
}

// 7. TwoSidedSplitCompactionMiddleSlot (Critical Regression Test)
static void test_two_sided_split_compaction() {
  constexpr int kWords = 8;

  // Case A: 2-slot case (pool_slabs = 4): A at [0,2), B at [2,3), [3,4) free; A requests 3 slabs.
  {
    SlabPool pool(4, 4 * kDefaultSlabTokens, 4 * kDefaultSlabTokens, kDefaultSlabTokens);
    check(pool.reserve(0, 2 * kDefaultSlabTokens).ok, "A -> [0,2)");
    check(pool.reserve(1, 1 * kDefaultSlabTokens).ok, "B -> [2,3)");
    std::vector<uint64_t> buf(4 * kWords, 0);
    std::vector<uint64_t> expA(2 * kWords), expB(1 * kWords);
    for (int i = 0; i < 2 * kWords; ++i) buf[size_t(i)] = expA[size_t(i)] = 0xA000ull + uint64_t(i);
    for (int i = 0; i < 1 * kWords; ++i) buf[2 * kWords + size_t(i)] = expB[size_t(i)] = 0xB000ull + uint64_t(i);

    auto res = pool.reserve(0, 3 * kDefaultSlabTokens);
    check(res.ok, "2-slot split compaction ok");
    check(res.moves.size() == 1, "1 move for B");
    check(res.moves[0].src_slab == 2 && res.moves[0].dst_slab == 3 && res.moves[0].count_slabs == 1 && res.moves[0].owner_slot == 1,
          "B shifted [2,3)->[3,4)");
    check(res.invalidated_slots == (1u << 1), "ONLY B invalidated; A base stayed 0");
    replay_moves_non_overlapping(res.moves, res.invalidated_slots, 4, kWords, buf);
    check(pool.base_slab(0) == 0 && pool.num_slabs(0) == 3, "A at [0,3)");
    check(pool.base_slab(1) == 3 && pool.num_slabs(1) == 1, "B at [3,4)");
    for (size_t i = 0; i < expA.size(); ++i) check(buf[i] == expA[i], "A exact");
    for (size_t i = 0; i < expB.size(); ++i) check(buf[3 * kWords + i] == expB[i], "B exact");
    check(pool.verify_invariants(), "invariants 2-slot");
  }

  // Case B: 3-slot middle case (pool_slabs = 6): [0,1) free, A at [1,2), B at [2,4), C at [4,5), [5,6) free;
  // B requests 4 slabs (delta = 2 == free_slabs).
  {
    SlabPool pool(4, 6 * kDefaultSlabTokens, 6 * kDefaultSlabTokens, kDefaultSlabTokens);
    check(pool.reserve(3, 1 * kDefaultSlabTokens).ok, "tmp -> [0,1)");
    check(pool.reserve(0, 1 * kDefaultSlabTokens).ok, "A -> [1,2)");
    check(pool.reserve(1, 2 * kDefaultSlabTokens).ok, "B -> [2,4)");
    check(pool.reserve(2, 1 * kDefaultSlabTokens).ok, "C -> [4,5)");
    check(pool.release(3) == (1u << 3), "free [0,1)");

    std::vector<uint64_t> buf(6 * kWords, 0);
    std::vector<uint64_t> expA(1 * kWords), expB(2 * kWords), expC(1 * kWords);
    for (int i = 0; i < 1 * kWords; ++i) buf[1 * kWords + size_t(i)] = expA[size_t(i)] = 0xAA00ull + uint64_t(i);
    for (int i = 0; i < 2 * kWords; ++i) buf[2 * kWords + size_t(i)] = expB[size_t(i)] = 0xBB00ull + uint64_t(i);
    for (int i = 0; i < 1 * kWords; ++i) buf[4 * kWords + size_t(i)] = expC[size_t(i)] = 0xCC00ull + uint64_t(i);

    auto res = pool.reserve(1, 4 * kDefaultSlabTokens);
    check(res.ok, "3-slot middle split compaction ok");
    check(res.invalidated_slots == ((1u << 0) | (1u << 1) | (1u << 2)), "A, B, C all shifted & invalidated");
    replay_moves_non_overlapping(res.moves, res.invalidated_slots, 6, kWords, buf);
    check(pool.base_slab(0) == 0 && pool.num_slabs(0) == 1, "A compacted left to [0,1)");
    check(pool.base_slab(1) == 1 && pool.num_slabs(1) == 4, "B shifted to [1,5)");
    check(pool.base_slab(2) == 5 && pool.num_slabs(2) == 1, "C compacted right to [5,6)");
    check(pool.free_slabs() == 0, "0 free slabs");
    for (size_t i = 0; i < expA.size(); ++i) check(buf[0 * kWords + i] == expA[i], "A exact");
    for (size_t i = 0; i < expB.size(); ++i) check(buf[1 * kWords + i] == expB[i], "B exact");
    for (size_t i = 0; i < expC.size(); ++i) check(buf[5 * kWords + i] == expC[i], "C exact");
    check(pool.verify_invariants(), "invariants 3-slot");
  }
}

// 8. FailureAtomicity
static void test_failure_atomicity() {
  SlabPool pool(4, 4 * kDefaultSlabTokens, 4 * kDefaultSlabTokens, kDefaultSlabTokens);
  check(pool.reserve(0, 2 * kDefaultSlabTokens).ok, "slot 0 -> 2 slabs");
  check(pool.reserve(1, 1 * kDefaultSlabTokens).ok, "slot 1 -> 1 slab");
  // free_slabs = 1. Ask for 2 more on slot 1 (delta=2 > free=1) and 2 on unallocated slot 2 (delta=2 > free=1)
  auto snap_state = [&](const SlabPool &p) {
    std::vector<int> v;
    v.push_back(p.free_slabs());
    for (int s = 0; s < 4; ++s) {
      v.push_back(p.base_slab(s));
      v.push_back(p.num_slabs(s));
    }
    return v;
  };
  const auto before = snap_state(pool);

  auto f1 = pool.reserve(1, 3 * kDefaultSlabTokens);
  check(!f1.ok && f1.moves.empty() && f1.invalidated_slots == 0, "fail 1 clean");
  check(snap_state(pool) == before && pool.verify_invariants(), "state bit-identical after fail 1");

  auto f2 = pool.reserve(2, 2 * kDefaultSlabTokens);
  check(!f2.ok && f2.moves.empty() && f2.invalidated_slots == 0, "fail 2 clean");
  check(snap_state(pool) == before && pool.verify_invariants(), "state bit-identical after fail 2");
}

// 9. TrimAndRelease
static void test_trim_and_release() {
  SlabPool pool(4, 4 * kDefaultSlabTokens, 6 * kDefaultSlabTokens, kDefaultSlabTokens);
  check(pool.reserve(0, 2 * kDefaultSlabTokens).ok, "slot 0 -> [0,2)");
  check(pool.reserve(1, 4 * kDefaultSlabTokens).ok, "slot 1 -> [2,6)");
  check(pool.base_slab(1) == 2 && pool.num_slabs(1) == 4 && pool.free_slabs() == 0, "initial");

  // Trim to 20000 -> keeps 2 slabs [2,4), frees [4,6), inv == 0
  check(pool.trim(1, 20000) == 0, "trim keeps base -> inv == 0");
  check(pool.base_slab(1) == 2 && pool.num_slabs(1) == 2 && pool.free_slabs() == 2, "trimmed to 2 slabs");
  check(pool.verify_invariants(), "invariants after trim 20000");

  // Trim to >= held is a no-op
  check(pool.trim(1, 32768) == 0 && pool.num_slabs(1) == 2, "trim >= held no-op");
  check(pool.trim(1, 50000) == 0 && pool.num_slabs(1) == 2, "trim > held no-op");

  // Trim to 16384 -> keeps 1 slab [2,3), inv == 0
  check(pool.trim(1, 16384) == 0, "trim to 1 slab -> inv == 0");
  check(pool.base_slab(1) == 2 && pool.num_slabs(1) == 1 && pool.free_slabs() == 3, "trimmed to 1 slab");

  // Trim to 0 -> releases all slabs, base_slab == -1, inv == (1u << 1)
  check(pool.trim(1, 0) == (1u << 1), "trim to 0 delegates to release");
  check(pool.base_slab(1) == -1 && pool.num_slabs(1) == 0 && pool.free_slabs() == 4, "released");

  // Idempotent release on unallocated slot
  check(pool.release(1) == 0 && pool.free_slabs() == 4, "idempotent release");
  check(pool.verify_invariants(), "invariants after release");
}

// 10. SlotRowsSig16SlotUniqueness
static void test_slot_rows_sig_16_slots() {
  static_assert(kMaxSlots == 16, "kMaxSlots must be 16");
  // n_segs == 16 vs n_segs == 0 must NOT collide!
  int sl16[16], rw16[16];
  for (int i = 0; i < 16; ++i) {
    sl16[i] = i;
    rw16[i] = 1;
  }
  const SlotRowsSig sig16 = pack_slot_rows_sig(sl16, rw16, 16);
  const SlotRowsSig sig0 = pack_slot_rows_sig(sl16, rw16, 0);
  check(sig16 != sig0 && sig16.n_segs == 16 && sig0.n_segs == 0, "n_segs 16 vs 0 distinct");
  for (int s = 0; s < 16; ++s) {
    check(slot_rows_sig_uses_slot(sig16, s), "sig16 uses every slot 0..15");
    check(!slot_rows_sig_uses_slot(sig0, s), "sig0 uses no slot");
  }

  // Slots 8..15 vs 0..7 must NOT collide!
  int sl_lo[8] = {0, 1, 2, 3, 4, 5, 6, 7};
  int sl_hi[8] = {8, 9, 10, 11, 12, 13, 14, 15};
  int rw8[8] = {2, 2, 2, 2, 2, 2, 2, 2};
  const SlotRowsSig s_lo = pack_slot_rows_sig(sl_lo, rw8, 8);
  const SlotRowsSig s_hi = pack_slot_rows_sig(sl_hi, rw8, 8);
  check(s_lo != s_hi, "slots 0..7 vs 8..15 distinct");
  for (int s = 0; s < 8; ++s) {
    check(slot_rows_sig_uses_slot(s_lo, s) && !slot_rows_sig_uses_slot(s_lo, s + 8), "s_lo membership");
    check(!slot_rows_sig_uses_slot(s_hi, s) && slot_rows_sig_uses_slot(s_hi, s + 8), "s_hi membership");
  }

  // Randomized collision-freedom check over 5,000 distinct (n_segs, seg_slot[], seg_rows[]) tuples
  std::mt19937_64 rng(0x165107A11Full);
  std::map<SlotRowsSig, std::vector<int>> seen;
  for (int trial = 0; trial < 5000; ++trial) {
    const int n = static_cast<int>((rng() % 16) + 1);
    std::vector<int> perm(16);
    for (int i = 0; i < 16; ++i) perm[static_cast<size_t>(i)] = i;
    std::shuffle(perm.begin(), perm.end(), rng);
    int ss[16]{}, sr[16]{};
    std::vector<int> key;
    key.push_back(n);
    for (int k = 0; k < n; ++k) {
      ss[k] = perm[static_cast<size_t>(k)];
      sr[k] = static_cast<int>((rng() % 16) + 1);
      key.push_back(ss[k]);
      key.push_back(sr[k]);
    }
    const SlotRowsSig sig = pack_slot_rows_sig(ss, sr, n);
    auto it = seen.find(sig);
    if (it != seen.end()) {
      check(it->second == key, "SlotRowsSig collision between distinct tuples!");
    } else {
      seen.emplace(sig, std::move(key));
    }
    for (int s = 0; s < 16; ++s) {
      const bool present = std::find(ss, ss + n, s) != (ss + n);
      check(slot_rows_sig_uses_slot(sig, s) == present, "slot_rows_sig_uses_slot exact match");
    }
  }

  // multi_slot_draft_depth(15, seqs, 16, 16)
  check(multi_slot_draft_depth(15, 1, 16, 16) == 15, "seqs=1 -> 15");
  check(multi_slot_draft_depth(15, 2, 16, 16) == 7, "seqs=2 -> 7");
  check(multi_slot_draft_depth(15, 3, 16, 16) == 4, "seqs=3 -> 4");
  check(multi_slot_draft_depth(15, 4, 16, 16) == 3, "seqs=4 -> 3");
  check(multi_slot_draft_depth(15, 8, 16, 16) == 1, "seqs=8 -> 1");
  for (int seqs = 9; seqs <= 16; ++seqs)
    check(multi_slot_draft_depth(15, seqs, 16, 16) == 0, "seqs 9..16 -> 0");
}

// 11. ServeOptionsValidation
static void test_serve_options_validation() {
  auto make_base = []() {
    serve::Options o;
    o.tp = 2;
    o.card = 0;
    o.kv = "int4";
    o.context = 262144;
    o.slots = 16;
    o.graphs = 1;
    o.drafter = 0;
    return o;
  };
  unsetenv("XEN_NEMO_TP_FABRIC");

  // Valid: --slots 16 --context 262144 --kv-pool-tokens 1048576 / -1 / 0
  {
    auto o = make_base();
    o.kv_pool_tokens = 1048576;
    validate_serve_options(o, true);
    o.kv_pool_tokens = -1;
    validate_serve_options(o, true);
    o.kv_pool_tokens = 0;
    validate_serve_options(o, true);
  }
  // Reject --slots 17
  {
    auto o = make_base();
    o.slots = 17;
    bool threw = false;
    try { validate_serve_options(o, true); } catch (const serve::OptionError &) { threw = true; }
    check(threw, "reject --slots 17");
  }
  // Reject --kv-pool-tokens 100000 --context 262144 (< ceil(262144/16384)*16384 = 262144)
  {
    auto o = make_base();
    o.kv_pool_tokens = 100000;
    bool threw = false;
    try { validate_serve_options(o, true); } catch (const serve::OptionError &) { threw = true; }
    check(threw, "reject pool < ceil(ctx/16384)*16384");
  }
  // Reject --kv-pool-tokens with XEN_NEMO_TP_FABRIC=0
  {
    setenv("XEN_NEMO_TP_FABRIC", "0", 1);
    auto o = make_base();
    o.kv_pool_tokens = 1048576;
    bool threw = false;
    try { validate_serve_options(o, true); } catch (const serve::OptionError &) { threw = true; }
    unsetenv("XEN_NEMO_TP_FABRIC");
    check(threw, "reject kv_pool_tokens with XEN_NEMO_TP_FABRIC=0");
  }
}

// ---------- 4.2 10,000-Step Randomized Fuzz Test with Simulated Flat GPU KV Buffer ----------

static void run_fuzz_config(int num_slots, int ctx, int64_t pool_tokens, uint64_t seed) {
  constexpr int kWordsPerSlab = 64;
  SlabPool pool(num_slots, ctx, pool_tokens, kDefaultSlabTokens);
  const int pool_slabs = pool.pool_slabs();
  std::vector<uint64_t> gpu_buf(size_t(pool_slabs) * kWordsPerSlab, 0);
  std::vector<std::vector<uint64_t>> shadow(static_cast<size_t>(num_slots));
  std::vector<int> written_slabs(static_cast<size_t>(num_slots), 0);

  std::mt19937_64 rng(seed);
  uint64_t move_count = 0;
  uint64_t multi_move_events = 0;
  uint64_t fail_count = 0;

  auto verify_all_contents = [&]() {
    check(pool.verify_invariants(), "fuzz verify_invariants");
    int64_t sum_held = 0;
    for (int s = 0; s < num_slots; ++s) {
      sum_held += pool.held_tokens(s);
      check(written_slabs[static_cast<size_t>(s)] <= pool.num_slabs(s), "written <= owned");
      if (written_slabs[static_cast<size_t>(s)] > 0) {
        check(pool.allocated(s), "written slot must be allocated");
        const int base = pool.base_slab(s);
        check(pool.slot_base_tok(s) == size_t(base) * kDefaultSlabTokens, "slot_base_tok matches base_slab");
        const size_t nwords = size_t(written_slabs[static_cast<size_t>(s)]) * kWordsPerSlab;
        check(shadow[static_cast<size_t>(s)].size() == nwords, "shadow size");
        check(std::memcmp(gpu_buf.data() + size_t(base) * kWordsPerSlab,
                          shadow[static_cast<size_t>(s)].data(),
                          nwords * sizeof(uint64_t)) == 0,
              "GPU buffer content bit-exact match with shadow!");
      }
    }
    check(pool.free_tokens() + sum_held == pool.pool_tokens(), "free + sum(held) == pool");
  };

  for (uint64_t step = 1; step <= 10000; ++step) {
    const uint64_t roll = rng() % 100;
    const int slot = static_cast<int>(rng() % static_cast<uint64_t>(num_slots));

    if (roll < 50) {
      // Reserve random tokens in [0, ctx]
      const int64_t target = static_cast<int64_t>(rng() % static_cast<uint64_t>(ctx + 1));
      const int prev_num = pool.num_slabs(slot);
      const int prev_base = pool.base_slab(slot);
      const int prev_free = pool.free_slabs();
      auto res = pool.reserve(slot, target);
      if (!res.ok) {
        ++fail_count;
        check(res.moves.empty() && res.invalidated_slots == 0, "failed reserve clean");
        check(pool.num_slabs(slot) == prev_num && pool.base_slab(slot) == prev_base && pool.free_slabs() == prev_free,
              "failed reserve atomic");
      } else {
        if (res.moves.size() >= 2) ++multi_move_events;
        move_count += res.moves.size();
        replay_moves_non_overlapping(res.moves, res.invalidated_slots, pool_slabs, kWordsPerSlab, gpu_buf);
        const int now_num = pool.num_slabs(slot);
        if (now_num > written_slabs[static_cast<size_t>(slot)]) {
          const int base = pool.base_slab(slot);
          shadow[static_cast<size_t>(slot)].resize(size_t(now_num) * kWordsPerSlab);
          for (int ls = written_slabs[static_cast<size_t>(slot)]; ls < now_num; ++ls) {
            for (int w = 0; w < kWordsPerSlab; ++w) {
              const uint64_t tag = (step << 20) ^ (uint64_t(slot) << 12) ^ (uint64_t(ls) << 6) ^ uint64_t(w);
              gpu_buf[size_t(base + ls) * kWordsPerSlab + size_t(w)] = tag;
              shadow[static_cast<size_t>(slot)][size_t(ls) * kWordsPerSlab + size_t(w)] = tag;
            }
          }
          written_slabs[static_cast<size_t>(slot)] = now_num;
        }
      }
    } else if (roll < 70) {
      // Trim
      const int64_t target = static_cast<int64_t>(rng() % static_cast<uint64_t>(ctx + 1));
      const int prev_base = pool.base_slab(slot);
      const uint32_t inv = pool.trim(slot, target);
      const int now_num = pool.num_slabs(slot);
      if (now_num == 0 && prev_base >= 0) {
        check(inv == (1u << slot), "trim to 0 invalidates slot");
      } else if (now_num > 0) {
        check(inv == 0 && pool.base_slab(slot) == prev_base, "trim > 0 keeps base and inv == 0");
      }
      if (written_slabs[static_cast<size_t>(slot)] > now_num) {
        written_slabs[static_cast<size_t>(slot)] = now_num;
        shadow[static_cast<size_t>(slot)].resize(size_t(now_num) * kWordsPerSlab);
      }
    } else if (roll < 85) {
      // Release
      const bool was_alloc = pool.allocated(slot);
      const uint32_t inv = pool.release(slot);
      check(inv == (was_alloc ? (1u << slot) : 0u), "release inv mask");
      written_slabs[static_cast<size_t>(slot)] = 0;
      shadow[static_cast<size_t>(slot)].clear();
    } else {
      // Fork: copy from a random live src into dst (dst may trigger compaction relocating src!)
      const int src = static_cast<int>(rng() % static_cast<uint64_t>(num_slots));
      const int dst = slot;
      if (src != dst && written_slabs[static_cast<size_t>(src)] > 0) {
        const int src_slabs = written_slabs[static_cast<size_t>(src)];
        const int64_t need_tok = int64_t(src_slabs) * kDefaultSlabTokens;
        auto res = pool.reserve(dst, need_tok);
        if (res.ok) {
          if (res.moves.size() >= 2) ++multi_move_events;
          move_count += res.moves.size();
          replay_moves_non_overlapping(res.moves, res.invalidated_slots, pool_slabs, kWordsPerSlab, gpu_buf);
          // Query src & dst bases AFTER reserve(dst) (which may have relocated src!)
          const int sb = pool.base_slab(src);
          const int db = pool.base_slab(dst);
          check(sb >= 0 && db >= 0 && sb != db, "fork bases valid & distinct");
          std::memcpy(gpu_buf.data() + size_t(db) * kWordsPerSlab,
                      gpu_buf.data() + size_t(sb) * kWordsPerSlab,
                      size_t(src_slabs) * kWordsPerSlab * sizeof(uint64_t));
          shadow[static_cast<size_t>(dst)] = shadow[static_cast<size_t>(src)];
          written_slabs[static_cast<size_t>(dst)] = src_slabs;
        }
      }
    }

    verify_all_contents();
  }

  check(move_count > 100 && multi_move_events > 20 && fail_count > 10,
        "fuzz exercised relocations, multi-move compactions, and capacity pressure");
}

// ---------- 4.3 Pure-CPU BatchEngine Integration Test ----------

struct MockPooledNemoModel final : public core::StepModel {
  static constexpr int kVocab = 64;
  static constexpr int kSlots = 16;
  static constexpr int kCtx = 65536;
  static constexpr int kPoolTok = 131072; // 8 slabs of 16384

  SlabPool pool;
  // Flat simulated KV token buffer: stores exact token IDs per token position in the pool!
  // Every SlabMove physically copies slabs in `kv_buf`, catching any addressing or relocation bug.
  std::vector<int32_t> kv_buf;
  std::vector<int> slot_pos;
  std::vector<int32_t> last_picks;

  struct Snap {
    bool live = false;
    int pos = 0;
    std::vector<int32_t> kv;
  };
  std::vector<Snap> snaps;

  bool spill_enabled = false;
  uint64_t next_spill_key = 1;
  std::unordered_map<uint64_t, std::vector<int32_t>> spill_store;
  bool force_next_spill_restore_oom = false;

  // Instrumentation counters
  std::atomic<int64_t> peak_held_tokens{0};
  std::atomic<int> max_concurrent_active{0};
  std::atomic<int> move_ops{0};
  std::atomic<int> resume_calls{0};
  std::atomic<int> trim_calls{0};
  std::atomic<int> snap_restore_calls{0};
  std::atomic<int> snap_fork_calls{0};
  std::atomic<int> snap_spill_calls{0};
  std::atomic<int> snap_restore_disk_calls{0};
  std::atomic<int> snap_restore_disk_misses{0};
  std::atomic<int> kv_spill_calls{0};
  std::atomic<int> kv_restore_calls{0};

  explicit MockPooledNemoModel(int snap_cap = 32, bool enable_spill = false)
      : pool(kSlots, kCtx, kPoolTok, kDefaultSlabTokens),
        kv_buf(size_t(kPoolTok), -1),
        slot_pos(kSlots, 0),
        snaps(static_cast<size_t>(snap_cap)),
        spill_enabled(enable_spill) {}

  static int32_t predict_from_kv(const int32_t *seq, int len) {
    // Deterministic hash of the full KV sequence so any KV corruption immediately changes output tokens!
    uint64_t h = 0xCBF29CE484222325ull;
    // Sample start, middle, end, and stride so 40K prompts stay fast (<1us) while verifying every slab!
    const int step = std::max(1, len / 256);
    for (int i = 0; i < len; i += step)
      h = (h ^ static_cast<uint64_t>(seq[i] + 1)) * 0x100000001B3ull;
    if (len > 0)
      h = (h ^ static_cast<uint64_t>(seq[len - 1] + 7)) * 0x100000001B3ull;
    h ^= static_cast<uint64_t>(len) * 0x9E3779B97F4A7C15ull;
    return static_cast<int32_t>(10 + (h % 40)); // never 0 (EOS)
  }

  void update_stats() {
    check(pool.verify_invariants(), "MockPooledNemoModel invariants");
    const int64_t held = pool.pool_tokens() - pool.free_tokens();
    check(held <= pool.pool_tokens(), "pool never exceeds pool_tokens");
    int64_t cur_peak = peak_held_tokens.load();
    while (held > cur_peak && !peak_held_tokens.compare_exchange_weak(cur_peak, held)) {}
  }

  int slots() const override { return kSlots; }
  int64_t capacity() const override { return kCtx; }
  int64_t vocab() const override { return kVocab; }
  int max_rows() const override { return kSlots; }
  int prefill_chunk() const override { return 4096; }
  bool prefix_strict() const override { return false; }

  int64_t kv_pool_tokens() const override { return pool.pool_tokens(); }
  int64_t kv_free_tokens() const override { return pool.free_tokens(); }
  int64_t kv_held_tokens(int slot) const override { return pool.held_tokens(slot); }
  int kv_page_tokens() const override { return pool.slab_tokens(); }
  int64_t kv_fill_tokens() const override {
    int64_t tot = 0;
    for (int p : slot_pos) tot += p;
    return tot;
  }

  bool kv_reserve(int slot, int64_t tokens) override {
    auto res = pool.reserve(slot, tokens);
    if (!res.ok) return false;
    const size_t st = static_cast<size_t>(pool.slab_tokens());
    for (const auto &mv : res.moves) {
      check(mv.dst_slab + mv.count_slabs <= mv.src_slab || mv.src_slab + mv.count_slabs <= mv.dst_slab,
            "MockModel non-overlap move");
      std::memcpy(kv_buf.data() + size_t(mv.dst_slab) * st,
                  kv_buf.data() + size_t(mv.src_slab) * st,
                  size_t(mv.count_slabs) * st * sizeof(int32_t));
      ++move_ops;
    }
    update_stats();
    return true;
  }

  void kv_release(int slot) override {
    if (slot >= 0 && slot < kSlots) {
      slot_pos[static_cast<size_t>(slot)] = 0;
      (void)pool.release(slot);
      update_stats();
    }
  }

  void kv_trim(int slot, int64_t tokens) override {
    if (slot >= 0 && slot < kSlots) {
      ++trim_calls;
      (void)pool.trim(slot, tokens);
      const int clamped = static_cast<int>(std::clamp<int64_t>(tokens, 0, kCtx));
      if (slot_pos[static_cast<size_t>(slot)] > clamped)
        slot_pos[static_cast<size_t>(slot)] = clamped;
      update_stats();
    }
  }

  void begin(int slot) override {
    check(slot >= 0 && slot < kSlots, "begin slot");
    slot_pos[static_cast<size_t>(slot)] = 0;
    (void)pool.release(slot);
    update_stats();
  }

  void prefill(int slot, const int32_t *tokens, int n, int32_t) override {
    const int p0 = slot_pos[static_cast<size_t>(slot)];
    check(kv_reserve(slot, int64_t(p0) + n), "prefill kv_reserve");
    const size_t base = pool.slot_base_tok(slot);
    std::memcpy(kv_buf.data() + base + size_t(p0), tokens, size_t(n) * sizeof(int32_t));
    slot_pos[static_cast<size_t>(slot)] = p0 + n;
    last_picks = {predict_from_kv(kv_buf.data() + base, p0 + n)};
  }

  int32_t prefill_pick() override { return last_picks.at(0); }
  void prefill_logits(std::vector<float> &out) override {
    out.assign(kVocab, -10.f);
    out[static_cast<size_t>(last_picks.at(0))] = 10.f;
  }

  void step(const std::vector<int> &sl, const int32_t *tokens) override {
    const int n = static_cast<int>(sl.size());
    int cur_max = max_concurrent_active.load();
    while (n > cur_max && !max_concurrent_active.compare_exchange_weak(cur_max, n)) {}
    for (int i = 0; i < n; ++i) {
      const int s = sl[static_cast<size_t>(i)];
      check(kv_reserve(s, int64_t(slot_pos[static_cast<size_t>(s)]) + 1), "step kv_reserve");
    }
    last_picks.resize(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      const int s = sl[static_cast<size_t>(i)];
      const int p0 = slot_pos[static_cast<size_t>(s)];
      const size_t base = pool.slot_base_tok(s);
      kv_buf[base + size_t(p0)] = tokens[i];
      slot_pos[static_cast<size_t>(s)] = p0 + 1;
      last_picks[static_cast<size_t>(i)] = predict_from_kv(kv_buf.data() + base, p0 + 1);
    }
  }

  void picks(int n, int32_t *out) override {
    for (int i = 0; i < n; ++i) out[i] = last_picks.at(static_cast<size_t>(i));
  }
  void logits(int n, std::vector<float> &out) override {
    out.assign(size_t(n) * kVocab, -10.f);
    for (int i = 0; i < n; ++i)
      out[size_t(i) * kVocab + size_t(last_picks[static_cast<size_t>(i)])] = 10.f;
  }

  int snap_capacity() const override { return static_cast<int>(snaps.size()); }
  bool snap_live(int slot) const override {
    return slot >= 0 && slot < kSlots && !snaps.empty() && slot_pos[static_cast<size_t>(slot)] > 0;
  }
  void resume(int slot) override {
    check(snap_live(slot), "resume requires snap_live (slot_pos > 0)");
    ++resume_calls;
  }
  int snap_save(int slot) override {
    const int pos = slot_pos[static_cast<size_t>(slot)];
    check(pos > 0, "snap_save pos > 0");
    for (int id = 0; id < snap_capacity(); ++id) {
      if (!snaps[static_cast<size_t>(id)].live) {
        auto &sn = snaps[static_cast<size_t>(id)];
        sn.live = true;
        sn.pos = pos;
        const size_t base = pool.slot_base_tok(slot);
        sn.kv.assign(kv_buf.begin() + static_cast<std::ptrdiff_t>(base),
                     kv_buf.begin() + static_cast<std::ptrdiff_t>(base + size_t(pos)));
        return id;
      }
    }
    return -1;
  }
  void snap_restore(int slot, int id) override {
    ++snap_restore_calls;
    const auto &sn = snaps.at(static_cast<size_t>(id));
    check(sn.live, "snap_restore live");
    check(kv_reserve(slot, sn.pos), "snap_restore reserve");
    const size_t base = pool.slot_base_tok(slot);
    std::memcpy(kv_buf.data() + base, sn.kv.data(), size_t(sn.pos) * sizeof(int32_t));
    slot_pos[static_cast<size_t>(slot)] = sn.pos;
  }
  void snap_fork(int dst, int src, int id) override {
    ++snap_fork_calls;
    if (id >= 0) {
      snap_restore(dst, id);
      return;
    }
    const int pos = slot_pos[static_cast<size_t>(src)];
    check(pos > 0, "snap_fork live src");
    if (dst == src) return;
    // Reserve dst BEFORE reading src's base (compaction may relocate src!)
    check(kv_reserve(dst, pos), "snap_fork reserve dst");
    const size_t sb = pool.slot_base_tok(src);
    const size_t db = pool.slot_base_tok(dst);
    std::memcpy(kv_buf.data() + db, kv_buf.data() + sb, size_t(pos) * sizeof(int32_t));
    slot_pos[static_cast<size_t>(dst)] = pos;
  }
  void snap_free(int id) override {
    if (id >= 0 && id < snap_capacity()) {
      snaps[static_cast<size_t>(id)].live = false;
      snaps[static_cast<size_t>(id)].pos = 0;
      snaps[static_cast<size_t>(id)].kv.clear();
    }
  }

  // Tier-2 single-record spill (spill_kv_record() == false!)
  bool spill_on() const override { return spill_enabled; }
  bool spill_ephemeral() const override { return true; }
  bool spill_kv_record() const override { return false; }
  uint64_t snap_spill(int slot, int id) override {
    if (!spill_enabled) return 0;
    ++snap_spill_calls;
    const uint64_t k = next_spill_key++;
    if (id >= 0 && id < snap_capacity() && snaps[static_cast<size_t>(id)].live) {
      spill_store[k] = snaps[static_cast<size_t>(id)].kv;
    } else {
      const int pos = slot_pos[static_cast<size_t>(slot)];
      const size_t base = pool.slot_base_tok(slot);
      spill_store[k].assign(kv_buf.begin() + static_cast<std::ptrdiff_t>(base),
                            kv_buf.begin() + static_cast<std::ptrdiff_t>(base + size_t(pos)));
    }
    return k;
  }
  bool snap_restore_disk(int slot, uint64_t key) override {
    ++snap_restore_disk_calls;
    auto it = spill_store.find(key);
    if (it == spill_store.end()) {
      ++snap_restore_disk_misses;
      return false;
    }
    if (force_next_spill_restore_oom) {
      force_next_spill_restore_oom = false;
      ++snap_restore_disk_misses;
      return false;
    }
    const int pos = static_cast<int>(it->second.size());
    if (!kv_reserve(slot, pos)) {
      ++snap_restore_disk_misses;
      return false;
    }
    const size_t base = pool.slot_base_tok(slot);
    std::memcpy(kv_buf.data() + base, it->second.data(), size_t(pos) * sizeof(int32_t));
    slot_pos[static_cast<size_t>(slot)] = pos;
    return true;
  }
  uint64_t kv_spill(int, int64_t) override {
    ++kv_spill_calls;
    return 0;
  }
  bool kv_restore(int, uint64_t, int64_t) override {
    ++kv_restore_calls;
    return false;
  }
  void spill_drop(uint64_t kv_key, uint64_t snap_key) override {
    if (kv_key) spill_store.erase(kv_key);
    if (snap_key) spill_store.erase(snap_key);
  }
  bool spill_has(uint64_t key) const override { return spill_store.find(key) != spill_store.end(); }
};

struct CollectSink final : public core::EventSink {
  std::mutex mu;
  std::condition_variable cv;
  std::unordered_map<uint64_t, std::vector<int32_t>> out;
  std::unordered_map<uint64_t, core::Finish> fin;
  void on_events(const core::Event *evs, size_t n) override {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < n; ++i) {
      auto &v = out[evs[i].id];
      for (int j = 0; j < evs[i].n; ++j) v.push_back(evs[i].tokens[j]);
      if (evs[i].finish != core::Finish::none) fin[evs[i].id] = evs[i].finish;
    }
    cv.notify_all();
  }
  bool wait_all(const std::vector<uint64_t> &ids, int timeout_s = 15) {
    std::unique_lock<std::mutex> lk(mu);
    return cv.wait_for(lk, std::chrono::seconds(timeout_s), [&] {
      for (uint64_t id : ids)
        if (fin.find(id) == fin.end()) return false;
      return true;
    });
  }
};

static std::vector<int32_t> expected_output(const std::vector<int32_t> &prompt, int max_tokens) {
  std::vector<int32_t> seq = prompt;
  std::vector<int32_t> out;
  out.reserve(static_cast<size_t>(max_tokens));
  for (int i = 0; i < max_tokens; ++i) {
    int32_t tok = MockPooledNemoModel::predict_from_kv(seq.data(), static_cast<int>(seq.size()));
    out.push_back(tok);
    seq.push_back(tok);
  }
  return out;
}

static void test_batch_engine_integration() {
  // 1. Concurrent 16-slot admission & decode (pool = 8 slabs = 128K -> 16 slots need 16 slabs if all active simultaneously;
  //    wait: 1 slab/slot = 16K, so in 128K pool (8 slabs) at most 8 slots run simultaneously while the remaining 8 queue,
  //    OR with a 16-slab pool all 16 run simultaneously! Let's test BOTH:
  //    (1a) 16-slab pool -> all 16 slots genuinely execute concurrently!
  //    (1b) 8-slab pool (128K) -> 16 short requests submitted simultaneously: pool caps at 8 active slabs, queues & completes all 16!)
  {
    // 1a: 16 slots all concurrently active (pool = 16 slabs = 256K)
    MockPooledNemoModel m16(32, false);
    m16.pool = SlabPool(16, 65536, 16 * kDefaultSlabTokens, kDefaultSlabTokens);
    m16.kv_buf.assign(16 * size_t(kDefaultSlabTokens), -1);

    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    bc.prefix_cache = false;
    core::BatchEngine eng(m16, bc);
    CollectSink sink;
    eng.start(&sink);

    std::vector<uint64_t> ids;
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 16; ++i) {
      std::vector<int32_t> p(32);
      for (int j = 0; j < 32; ++j) p[static_cast<size_t>(j)] = static_cast<int32_t>(1 + ((i * 7 + j) % 50));
      prompts.push_back(p);
      core::SamplingParams sp;
      sp.temperature = 0.0f;
      sp.max_tokens = 25;
      ids.push_back(static_cast<uint64_t>(i + 1));
      eng.submit(ids.back(), p, sp);
    }
    check(sink.wait_all(ids), "16-slot concurrent requests completed");
    eng.stop();
    check(m16.max_concurrent_active.load() >= 12, "high concurrency achieved across 16 slots");
    check(m16.peak_held_tokens.load() <= m16.pool.pool_tokens(), "peak held <= pool_tokens");
    for (int i = 0; i < 16; ++i) {
      check(sink.fin[ids[static_cast<size_t>(i)]] == core::Finish::length, "finished cleanly");
      check(sink.out[ids[static_cast<size_t>(i)]] == expected_output(prompts[static_cast<size_t>(i)], 25),
            "16-slot exact output parity");
    }
  }

  // 1b + 2: 8-slab (128K) pool: submit 16 short requests simultaneously AND 6 requests of 40,000 tokens each
  // (each needs 3 slabs = 48K, so only 2 fit simultaneously in 128K pool!).
  {
    MockPooledNemoModel m(32, false);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    bc.prefix_cache = true;
    bc.prefix_live = true;
    bc.prefix_min_tokens = 512;
    core::BatchEngine eng(m, bc);
    CollectSink sink;
    eng.start(&sink);

    // 16 short requests submitted simultaneously against 8-slab pool -> queues & evicts parked slots cleanly
    std::vector<uint64_t> short_ids;
    std::vector<std::vector<int32_t>> short_prompts;
    for (int i = 0; i < 16; ++i) {
      std::vector<int32_t> p(64);
      for (int j = 0; j < 64; ++j) p[static_cast<size_t>(j)] = static_cast<int32_t>(1 + ((i * 13 + j) % 50));
      short_prompts.push_back(p);
      core::SamplingParams sp;
      sp.temperature = 0.0f;
      sp.max_tokens = 8;
      short_ids.push_back(static_cast<uint64_t>(100 + i));
      eng.submit(short_ids.back(), p, sp);
    }
    check(sink.wait_all(short_ids), "16 short requests on 8-slab pool completed");
    for (int i = 0; i < 16; ++i) {
      check(sink.out[short_ids[static_cast<size_t>(i)]] == expected_output(short_prompts[static_cast<size_t>(i)], 8),
            "short req parity");
    }

    // 6 requests of 40,000 tokens each (3 slabs = 48K each; only 2 fit in 128K pool simultaneously)
    std::vector<uint64_t> big_ids;
    std::vector<std::vector<int32_t>> big_prompts;
    for (int i = 0; i < 6; ++i) {
      std::vector<int32_t> p(40000);
      for (int j = 0; j < 40000; ++j) p[static_cast<size_t>(j)] = static_cast<int32_t>(1 + ((i * 17 + j) % 50));
      big_prompts.push_back(p);
      core::SamplingParams sp;
      sp.temperature = 0.0f;
      sp.max_tokens = 4;
      big_ids.push_back(static_cast<uint64_t>(200 + i));
      eng.submit(big_ids.back(), p, sp);
    }
    check(sink.wait_all(big_ids, 30), "6 x 40K requests on 128K pool completed without throwing");
    eng.stop();
    check(m.peak_held_tokens.load() <= m.pool.pool_tokens(), "never exceeded 128K pool");
    for (int i = 0; i < 6; ++i) {
      check(sink.fin[big_ids[static_cast<size_t>(i)]] == core::Finish::length, "40K req finished cleanly");
      check(sink.out[big_ids[static_cast<size_t>(i)]] == expected_output(big_prompts[static_cast<size_t>(i)], 4),
            "40K req exact token parity");
    }
  }

  // 3. Prefix-cache in_place trim + resume + snap_restore + snap_fork (including compaction during snap_fork)
  {
    MockPooledNemoModel m(32, false);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    bc.prefix_cache = true;
    bc.prefix_live = true;
    bc.prefix_min_tokens = 512;
    core::BatchEngine eng(m, bc);
    CollectSink sink;
    eng.start(&sink);

    // Base prefix of 20,000 tokens (2 slabs = 32K) + 100-token tail -> parks slot with live state & snapshot
    std::vector<int32_t> prefix(20000);
    for (int i = 0; i < 20000; ++i) prefix[static_cast<size_t>(i)] = static_cast<int32_t>(1 + (i % 45));
    std::vector<int32_t> p1 = prefix;
    for (int i = 0; i < 100; ++i) p1.push_back(static_cast<int32_t>(5 + (i % 20)));
    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 6;
    eng.submit(1, p1, sp);
    check(sink.wait_all({1}), "req1 finished");
    check(sink.out[1] == expected_output(p1, 6), "req1 parity");

    // Req 2 continues EXACT p1 + generated output -> triggers in_place live reuse (kv_trim + resume)!
    std::vector<int32_t> p2 = p1;
    p2.insert(p2.end(), sink.out[1].begin(), sink.out[1].end());
    p2.push_back(33);
    p2.push_back(34);
    eng.submit(2, p2, sp);
    check(sink.wait_all({2}), "req2 in_place resume finished");
    check(sink.out[2] == expected_output(p2, 6), "req2 parity");
    check(m.trim_calls.load() > 0 && m.resume_calls.load() > 0, "in_place kv_trim + resume exercised");

    // Req 3 & Req 4 share the first 12,000 tokens (snapshot at chunk boundary) and diverge -> triggers snap_fork!
    std::vector<int32_t> p3(prefix.begin(), prefix.begin() + 12000);
    std::vector<int32_t> p4(prefix.begin(), prefix.begin() + 12000);
    for (int i = 0; i < 40; ++i) {
      p3.push_back(static_cast<int32_t>(2 + (i % 15)));
      p4.push_back(static_cast<int32_t>(20 + (i % 15)));
    }
    core::SamplingParams sp_long;
    sp_long.temperature = 0.0f;
    sp_long.max_tokens = 20;
    eng.submit(3, p3, sp_long);
    eng.submit(4, p4, sp_long);
    check(sink.wait_all({3, 4}), "req3 & req4 forked requests finished");
    check(sink.out[3] == expected_output(p3, 20), "req3 parity");
    check(sink.out[4] == expected_output(p4, 20), "req4 parity");
    check(m.snap_fork_calls.load() > 0 || m.snap_restore_calls.load() > 0, "prefix snap_fork/snap_restore exercised");
    eng.stop();

    // Direct live snap_fork under forced compaction relocating src!
    MockPooledNemoModel mf(8, false);
    // Pool has 8 slabs: slot 0 at [0,2), slot 1 at [2,5) (3 slabs), slot 2 at [5,7) (2 slabs) -> [7,8) free.
    // Release slot 0 -> [0,2) free (2 slabs) + [7,8) free (1 slab) = 3 free slabs fragmented!
    // Now snap_fork(dst=3, src=1, id=-1) needs 3 slabs -> triggers compaction relocating src=1 from [2,5) to [0,3)!
    std::vector<int32_t> s0_toks(20000, 7);
    std::vector<int32_t> s1_toks(35000); // 3 slabs
    for (size_t i = 0; i < s1_toks.size(); ++i) s1_toks[i] = static_cast<int32_t>(1 + (i % 47));
    std::vector<int32_t> s2_toks(20000, 9);
    mf.prefill(0, s0_toks.data(), static_cast<int>(s0_toks.size()), -1);
    mf.prefill(1, s1_toks.data(), static_cast<int>(s1_toks.size()), -1);
    mf.prefill(2, s2_toks.data(), static_cast<int>(s2_toks.size()), -1);
    mf.kv_release(0); // fragmented: [0,2) free, [2,5) src=1, [5,7) slot 2, [7,8) free
    check(mf.pool.base_slab(1) == 2 && mf.pool.free_slabs() == 3, "fragmented pre-fork layout");
    mf.snap_fork(3, 1, -1); // must compact src=1 and slot 2, then copy from src=1's NEW base!
    check(mf.pool.base_slab(1) != 2, "src was actually relocated during snap_fork");
    check(mf.slot_pos[3] == 35000, "dst forked pos exact");
    const size_t sb = mf.pool.slot_base_tok(1);
    const size_t db = mf.pool.slot_base_tok(3);
    check(std::memcmp(mf.kv_buf.data() + sb, mf.kv_buf.data() + db, 35000 * sizeof(int32_t)) == 0,
          "snap_fork after src relocation is 100% bit-exact!");
  }

  // 4. Tier-2 spill/restore with spill_kv_record() == false (zero kv_spill / kv_restore calls!)
  //    AND clean false return fallback to cold prefill on restore miss/OOM.
  {
    MockPooledNemoModel m(32, /*enable_spill=*/true);
    core::BatchConfig bc;
    bc.eos_ids = {0};
    bc.log_interval_s = 0;
    bc.lookup = 0;
    bc.prefix_cache = true;
    bc.prefix_min_tokens = 4096;
    bc.kv_spill_dir = "ram";
    bc.kv_spill_min_tokens = 4096;
    bc.kv_spill_records = 32;
    core::BatchEngine eng(m, bc);
    CollectSink sink;
    eng.start(&sink);

    // Run 3 distinct 40,000-token prompts sequentially (each 3 slabs = 48K).
    // Pool is 128K (8 slabs), so #3 forces eviction of #1's parked slot -> Tier-2 snap_spill()!
    std::vector<std::vector<int32_t>> big(3, std::vector<int32_t>(40000));
    for (int k = 0; k < 3; ++k) {
      for (int i = 0; i < 40000; ++i) big[static_cast<size_t>(k)][static_cast<size_t>(i)] = static_cast<int32_t>(1 + ((k * 19 + i) % 45));
      core::SamplingParams sp;
      sp.temperature = 0.0f;
      sp.max_tokens = 4;
      eng.submit(static_cast<uint64_t>(k + 1), big[static_cast<size_t>(k)], sp);
      check(sink.wait_all({static_cast<uint64_t>(k + 1)}), "spill setup req finished");
      check(sink.out[static_cast<uint64_t>(k + 1)] == expected_output(big[static_cast<size_t>(k)], 4), "spill setup parity");
    }
    check(m.snap_spill_calls.load() >= 1, "Tier-2 snap_spill triggered on eviction");
    check(m.kv_spill_calls.load() == 0, "ZERO kv_spill calls (spill_kv_record() == false!)");

    // Submit follow-up sharing big[0]'s prefix -> reloads from Tier-2 via snap_restore_disk()!
    std::vector<int32_t> follow0 = big[0];
    follow0.push_back(41);
    follow0.push_back(42);
    {
      core::SamplingParams sp;
      sp.temperature = 0.0f;
      sp.max_tokens = 5;
      eng.submit(10, follow0, sp);
      check(sink.wait_all({10}), "Tier-2 reload req finished");
      check(sink.out[10] == expected_output(follow0, 5), "Tier-2 reload exact parity");
    }
    check(m.snap_restore_disk_calls.load() >= 1, "Tier-2 snap_restore_disk called");
    check(m.kv_spill_calls.load() == 0 && m.kv_restore_calls.load() == 0,
          "ZERO kv_spill and ZERO kv_restore calls (no double-spill!)");

    // Now force next snap_restore_disk to return false (simulating pool exhaustion on restore)
    // and submit follow-up to big[1] (which was spilled when follow0 loaded) -> clean cold prefill fallback!
    m.force_next_spill_restore_oom = true;
    std::vector<int32_t> follow1 = big[1];
    follow1.push_back(43);
    follow1.push_back(44);
    {
      core::SamplingParams sp;
      sp.temperature = 0.0f;
      sp.max_tokens = 5;
      eng.submit(11, follow1, sp);
      check(sink.wait_all({11}), "Tier-2 restore-miss fallback req finished");
      check(sink.out[11] == expected_output(follow1, 5), "Tier-2 restore-miss cold prefill parity");
    }
    eng.stop();
    check(m.snap_restore_disk_misses.load() >= 1, "snap_restore_disk miss cleanly fell back to cold prefill");
    check(m.kv_spill_calls.load() == 0 && m.kv_restore_calls.load() == 0, "still zero kv_spill/kv_restore");
  }
}

// 14. Non-slab-aligned context (167,936) & edge-case CLI/pool validation
static void test_non_slab_aligned_ctx_and_edges() {
  // ctx = 167936 -> ceil(167936 / 16384) = 11 slabs -> min_pool = 180224
  {
    SlabPool pool(16, 167936, 180224, kDefaultSlabTokens);
    check(pool.enabled(), "167936 ctx pool enabled");
    check(pool.slot_max_slabs() == 11, "slot_max_slabs == 11");
    check(pool.pool_slabs() == 11 && pool.pool_tokens() == 180224, "pool_slabs == 11 (180224 tok)");
    auto ok_res = pool.reserve(0, 167936);
    check(ok_res.ok && pool.num_slabs(0) == 11 && pool.free_slabs() == 0, "reserve(0, 167936) succeeds");
    auto over_res = pool.reserve(0, 167937);
    check(!over_res.ok && over_res.moves.empty() && over_res.invalidated_slots == 0, "reserve(0, 167937) fails atomically");
    check(pool.num_slabs(0) == 11 && pool.verify_invariants(), "state unchanged after over-ctx reserve");
  }
  // SlabPool rejects 167936 (10 slabs < 11) and sub-slab positive values (1, 16383)
  for (int64_t bad_pool : {int64_t(1), int64_t(16383), int64_t(167936)}) {
    bool threw = false;
    try {
      SlabPool bad(16, 167936, bad_pool, kDefaultSlabTokens);
      (void)bad;
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    check(threw, "SlabPool must reject pool_tokens=" + std::to_string(bad_pool) + " for ctx=167936");
  }
  // validate_serve_options edge checks
  unsetenv("XEN_NEMO_TP_FABRIC");
  auto make_opt = []() {
    serve::Options o;
    o.tp = 2;
    o.card = 0;
    o.kv = "int4";
    o.context = 167936;
    o.slots = 16;
    o.graphs = 1;
    o.drafter = 0;
    return o;
  };
  {
    auto o = make_opt();
    o.kv_pool_tokens = 180224;
    validate_serve_options(o, true); // exact min_pool accepted
  }
  for (int64_t bad_pool : {int64_t(1), int64_t(16383), int64_t(167936)}) {
    auto o = make_opt();
    o.kv_pool_tokens = bad_pool;
    bool threw = false;
    try { validate_serve_options(o, true); } catch (const serve::OptionError &) { threw = true; }
    check(threw, "validate_serve_options rejects kv_pool_tokens=" + std::to_string(bad_pool));
  }
  {
    auto o = make_opt();
    o.slots = 0;
    bool threw = false;
    try { validate_serve_options(o, true); } catch (const serve::OptionError &) { threw = true; }
    check(threw, "validate_serve_options rejects --slots 0");
  }
}

// 15. Speculative kv_ahead() headroom (plain, MTP, DBlaze-2, and copy-lookup + MTP combined)
static void test_speculative_kv_ahead() {
  // Plain decode
  check(compute_kv_ahead(0, false, 16, false, 0, false, 0) == 1, "plain kv_ahead == 1");
  // MTP-3 alone
  check(compute_kv_ahead(3, false, 16, false, 0, true, 3) == 8, "MTP-3 kv_ahead == 8 (2 + 2*3)");
  // copy-lookup (16 rows) alone
  check(compute_kv_ahead(0, true, 16, false, 0, false, 0) == 16, "copy-lookup 16 rows alone == 16");
  // copy-lookup (16 rows) + MTP-3 combined: must cover verify(16) + post-accept mtp_propose(3) = 19!
  check(compute_kv_ahead(3, true, 16, false, 0, true, 3) == 19, "copy-lookup(16) + MTP(3) == 19");
  check(compute_kv_ahead(0, true, 16, false, 0, true, 3) == 19, "copy-lookup(16) + MTP(3) at depth=0 == 19");
  // DBlaze-2 depth=15
  check(compute_kv_ahead(15, false, 16, true, 15, false, 0) == 32, "DBlaze-2 d=15 == 32");
  check(compute_kv_ahead(0, false, 16, true, 15, false, 0) == 16, "DBlaze-2 d=0 multi-slot == 16");
  // Boundary scenario: position 16368 + copy_lookup(16) + MTP(3) = 16387 > 16384 -> forces slab 2 reservation!
  SlabPool pool(4, 65536, 65536, kDefaultSlabTokens);
  check(pool.reserve(0, 16368).ok && pool.num_slabs(0) == 1, "pos 16368 fits in 1 slab");
  const int64_t ahead = compute_kv_ahead(3, true, 16, false, 0, true, 3);
  check(pool.reserve(0, 16368 + ahead).ok && pool.num_slabs(0) == 2,
        "16368 + kv_ahead(copy16+MTP3)=16387 proactively reserves 2nd slab");
}

// 16. Decode-time slab-boundary crossing + BatchEngine preemption -> Tier-2 spill -> kv_release -> resume_ + active compaction
static void test_decode_boundary_preemption_and_compaction() {
  MockPooledNemoModel m(32, /*enable_spill=*/true);
  // Tight 6-slab (98,304-tok) pool: 4 concurrent 16,380-token prompts start at 1 slab each (4 slabs used, 2 free).
  // After 5 decode tokens, all 4 cross the 16,384 boundary (need 2 slabs each = 8 slabs > 6 slabs!),
  // triggering active-slot compaction/relocation AND BatchEngine preemption -> Tier-2 spill -> resume_!
  m.pool = SlabPool(16, 65536, 6 * kDefaultSlabTokens, kDefaultSlabTokens);
  m.kv_buf.assign(6 * size_t(kDefaultSlabTokens), -1);

  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.lookup = 0;
  bc.prefix_cache = true;
  bc.prefix_live = true;
  bc.prefix_min_tokens = 4096;
  bc.kv_spill_dir = "ram";
  bc.kv_spill_min_tokens = 4096;
  bc.kv_spill_records = 32;
  core::BatchEngine eng(m, bc);
  CollectSink sink;
  eng.start(&sink);

  std::vector<uint64_t> ids;
  std::vector<std::vector<int32_t>> prompts;
  // 16,350-token prompts (< 16,384 => 1 slab each): all 4 finish prefill before any reaches 16,384,
  // so all 4 decode concurrently at 1 slab each (4/6 slabs), then sequentially cross 16,384 -> active
  // compaction at 5/6 & 6/6 slabs, then mandatory BatchEngine preemption -> Tier-2 spill -> resume_!
  for (int i = 0; i < 4; ++i) {
    std::vector<int32_t> p(16350);
    for (int j = 0; j < 16350; ++j)
      p[static_cast<size_t>(j)] = static_cast<int32_t>(1 + ((i * 29 + j) % 45));
    prompts.push_back(p);
    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 120;
    ids.push_back(static_cast<uint64_t>(500 + i));
    eng.submit(ids.back(), p, sp);
  }
  check(sink.wait_all(ids, 30), "all 4 boundary-crossing preempted requests completed");
  const auto st = eng.stats();
  eng.stop();

  check(st.preemptions >= 1, "BatchEngine preempted at least 1 active decoding request at 16K slab boundary");
  check(m.move_ops.load() >= 1, "active-slot slab compaction/relocation occurred during decode growth");
  check(m.peak_held_tokens.load() <= m.pool.pool_tokens(), "peak held never exceeded 6-slab pool");
  check(m.kv_spill_calls.load() == 0 && m.kv_restore_calls.load() == 0, "zero double-spill during preemption");
  for (int i = 0; i < 4; ++i) {
    check(sink.fin[ids[static_cast<size_t>(i)]] == core::Finish::length, "preempted/resumed req finished cleanly");
    check(sink.out[ids[static_cast<size_t>(i)]] == expected_output(prompts[static_cast<size_t>(i)], 120),
          "preempted/resumed req exact token parity");
  }
}

// 17. Mid-decode cancel() + governor_trim_prefix_cache() zero-leak assertion
static void test_cancel_and_governor_trim_zero_leak() {
  MockPooledNemoModel m(32, /*enable_spill=*/false);
  core::BatchConfig bc;
  bc.eos_ids = {0};
  bc.log_interval_s = 0;
  bc.lookup = 0;
  bc.prefix_cache = true;
  bc.prefix_live = true;
  bc.prefix_min_tokens = 512;
  core::BatchEngine eng(m, bc);
  CollectSink sink;
  eng.start(&sink);

  std::vector<uint64_t> ids;
  std::vector<std::vector<int32_t>> prompts;
  for (int i = 0; i < 8; ++i) {
    std::vector<int32_t> p(10000);
    for (int j = 0; j < 10000; ++j)
      p[static_cast<size_t>(j)] = static_cast<int32_t>(1 + ((i * 11 + j) % 45));
    prompts.push_back(p);
    core::SamplingParams sp;
    sp.temperature = 0.0f;
    sp.max_tokens = 80;
    ids.push_back(static_cast<uint64_t>(700 + i));
    eng.submit(ids.back(), p, sp);
  }
  // Wait briefly until at least one token is emitted on any request, then cancel 4 requests mid-decode
  {
    std::unique_lock<std::mutex> lk(sink.mu);
    sink.cv.wait_for(lk, std::chrono::seconds(5), [&] {
      for (uint64_t id : ids)
        if (!sink.out[id].empty()) return true;
      return false;
    });
  }
  for (int i = 0; i < 4; ++i)
    eng.cancel(ids[static_cast<size_t>(i)]);

  check(sink.wait_all(ids, 20), "all 8 requests (4 cancelled + 4 completed) drained cleanly");
  for (int i = 4; i < 8; ++i) {
    check(sink.fin[ids[static_cast<size_t>(i)]] == core::Finish::length, "uncancelled req completed");
    check(sink.out[ids[static_cast<size_t>(i)]] == expected_output(prompts[static_cast<size_t>(i)], 80),
          "uncancelled req exact parity after sibling cancellations");
  }

  // Evict all parked prefix-cache entries via governor_trim_prefix_cache() and verify ZERO slab leaks!
  int trims = 0;
  while (eng.governor_trim_prefix_cache()) {
    ++trims;
    check(trims <= 64, "governor_trim_prefix_cache loop bounded");
  }
  eng.stop();

  check(m.kv_free_tokens() == m.kv_pool_tokens(), "zero leaked slabs after cancel + governor trim");
  check(m.kv_fill_tokens() == 0, "zero residual slot_pos after drain + governor trim");
  for (int s = 0; s < MockPooledNemoModel::kSlots; ++s)
    check(m.kv_held_tokens(s) == 0, "every slot holds 0 tokens after governor trim");
  check(m.pool.verify_invariants(), "pool invariants hold after cancel + governor trim");
}

int main() {
  try {
    test_fixed_mode_identity();
    std::cout << "[PASS] 1. FixedModeIdentity\n";
    test_pool_rounding_and_bounds();
    std::cout << "[PASS] 2. PoolRoundingAndBounds\n";
    test_fast_path_in_place_growth();
    std::cout << "[PASS] 3. FastPathInPlaceGrowth\n";
    test_fast_path_hole_relocate();
    std::cout << "[PASS] 4. FastPathHoleRelocate\n";
    test_slow_path_left_shift_overlap();
    std::cout << "[PASS] 5. SlowPathLeftShiftOverlap\n";
    test_slow_path_right_shift_overlap();
    std::cout << "[PASS] 6. SlowPathRightShiftOverlap\n";
    test_two_sided_split_compaction();
    std::cout << "[PASS] 7. TwoSidedSplitCompactionMiddleSlot\n";
    test_failure_atomicity();
    std::cout << "[PASS] 8. FailureAtomicity\n";
    test_trim_and_release();
    std::cout << "[PASS] 9. TrimAndRelease\n";
    test_slot_rows_sig_16_slots();
    std::cout << "[PASS] 10. SlotRowsSig16SlotUniqueness\n";
    test_serve_options_validation();
    std::cout << "[PASS] 11. ServeOptionsValidation\n";

    run_fuzz_config(16, 65536, 262144, 0x51AB0001ull);
    std::cout << "[PASS] 12a. Fuzz 10,000 steps (16 slots, 64K ctx, 256K pool / 16 slabs)\n";
    run_fuzz_config(16, 131072, 327680, 0x51AB0002ull);
    std::cout << "[PASS] 12b. Fuzz 10,000 steps (16 slots, 128K ctx, 320K pool / 20 slabs)\n";

    test_batch_engine_integration();
    std::cout << "[PASS] 13. BatchEngine 16-slot + pressure + prefix + Tier-2 spill integration\n";
    test_non_slab_aligned_ctx_and_edges();
    std::cout << "[PASS] 14. NonSlabAlignedCtxAndEdges (ctx=167936, sub-slab & slots=0 refusals)\n";
    test_speculative_kv_ahead();
    std::cout << "[PASS] 15. SpeculativeKvAhead (copy-lookup + MTP combined headroom)\n";
    test_decode_boundary_preemption_and_compaction();
    std::cout << "[PASS] 16. DecodeBoundaryPreemptionAndCompaction (active-slot relocate + preempt + resume)\n";
    test_cancel_and_governor_trim_zero_leak();
    std::cout << "[PASS] 17. CancelMidDecodeAndGovernorTrimZeroLeak\n";

    std::cout << "ALL NEMOCHONK SLAB POOL TESTS PASSED!\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}

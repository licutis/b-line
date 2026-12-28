#pragma once
// Contiguous elastic slab KV pool allocator for NemoChonk DSA layers (Option 2B).
// Pure C++20, zero SYCL/GPU dependencies so both TpModel and standalone host tests
// compile and verify the exact same allocator and compaction invariants.

#include "xenithium/arch/nemochonk/arch.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace xenithium::arch::nemochonk {

inline constexpr int kDefaultSlabTokens = 16384;

// Exact KV lookahead headroom required by BatchEngine::kv_ensure() for one NemoChonk decode/verify step.
// Accounts for copy-lookup (up to copy_max_rows) + post-accept MTP propose (up to mtp_depth) combined.
inline int64_t compute_kv_ahead(int depth, bool copy_lookup, int copy_max_rows, bool has_dflash, int dflash_depth,
                                bool has_mtp, int mtp_depth) {
  const int64_t d = std::max<int64_t>(0, depth);
  const int64_t verify_rows = std::max<int64_t>({d > 0 ? 1 + d : 1,
                                                 copy_lookup ? static_cast<int64_t>(copy_max_rows) : 1,
                                                 has_dflash ? static_cast<int64_t>(1 + dflash_depth) : 1});
  const int64_t post_mtp = (has_mtp && mtp_depth > 0) ? std::max<int64_t>(d, static_cast<int64_t>(mtp_depth)) : 0;
  return std::max<int64_t>(d > 0 ? 2 + 2 * d : 1, verify_rows + post_mtp);
}

// One strictly non-overlapping GPU D2D slab-range copy.
// Executing a sequence of SlabMoves in order on an in-order queue is guaranteed
// aliasing-free even when a slot shifts across an overlapping address range.
struct SlabMove {
  int src_slab = 0;     // source start slab index in [0, pool_slabs)
  int dst_slab = 0;     // destination start slab index in [0, pool_slabs)
  int count_slabs = 0;  // > 0; guaranteed disjoint: [src, src+count) ∩ [dst, dst+count) == empty
  int owner_slot = -1;  // slot whose KV payload is being moved
};

struct SlabReserveResult {
  bool ok = false;
  std::vector<SlabMove> moves;     // ordered non-overlapping D2D copies to execute on all cards
  uint32_t invalidated_slots = 0;  // bitmask of slots whose base_slab changed (requires SYCL graph invalidation)
};

// Shifts [src, src + len) LEFT to [dst, dst + len) where dst < src.
// Precondition: [dst, src) is free (contains no live data needed by this or later moves).
inline void emit_left_shift(int src, int dst, int len, int owner, std::vector<SlabMove> &moves) {
  if (len <= 0 || dst >= src)
    return;
  const int gap = src - dst;
  for (int off = 0; off < len; off += gap) {
    const int chunk = std::min(gap, len - off);
    moves.push_back(SlabMove{src + off, dst + off, chunk, owner});
  }
}

// Shifts [src, src + len) RIGHT to [dst, dst + len) where dst > src.
// Precondition: [src + len, dst + len) is free (contains no live data needed by this or later moves).
inline void emit_right_shift(int src, int dst, int len, int owner, std::vector<SlabMove> &moves) {
  if (len <= 0 || dst <= src)
    return;
  const int gap = dst - src;
  for (int rem = len; rem > 0;) {
    const int chunk = std::min(gap, rem);
    const int off = rem - chunk;
    moves.push_back(SlabMove{src + off, dst + off, chunk, owner});
    rem -= chunk;
  }
}

class SlabPool {
public:
  struct SlotState {
    int base_slab = -1;  // -1 when num_slabs == 0 (unallocated)
    int num_slabs = 0;   // number of contiguous slabs currently owned
  };

  SlabPool() = default;

  // pool_tokens == 0 -> fixed contiguous mode (100% identical to upstream v1.5.13).
  // pool_tokens > 0  -> elastic pooled mode with pool_slabs = pool_tokens / slab_tokens.
  SlabPool(int num_slots, int ctx, int64_t pool_tokens, int slab_tokens = kDefaultSlabTokens)
      : num_slots_(num_slots), ctx_(ctx), slab_tokens_(slab_tokens) {
    if (num_slots < 1 || num_slots > kMaxSlots)
      throw std::invalid_argument("SlabPool: num_slots out of range");
    if (ctx < 1)
      throw std::invalid_argument("SlabPool: ctx must be >= 1");
    if (slab_tokens < 1)
      throw std::invalid_argument("SlabPool: slab_tokens must be >= 1");
    if (pool_tokens < 0)
      throw std::invalid_argument("SlabPool: pool_tokens must be >= 0");

    const int64_t sms = (static_cast<int64_t>(ctx) + slab_tokens - 1) / slab_tokens;
    if (sms > std::numeric_limits<int>::max())
      throw std::invalid_argument("SlabPool: slot_max_slabs overflow");
    slot_max_slabs_ = static_cast<int>(sms);
    slots_.assign(static_cast<size_t>(num_slots_), SlotState{});

    if (pool_tokens == 0) {
      enabled_ = false;
      pool_slabs_ = 0;
      free_slabs_ = 0;
      return;
    }

    const int64_t ps = pool_tokens / slab_tokens;
    if (ps < slot_max_slabs_ || ps > std::numeric_limits<int>::max())
      throw std::invalid_argument("SlabPool: pool_tokens must cover at least ceil(ctx / slab_tokens) slabs");
    enabled_ = true;
    pool_slabs_ = static_cast<int>(ps);
    free_slabs_ = pool_slabs_;
    owner_.assign(static_cast<size_t>(pool_slabs_), static_cast<int8_t>(-1));
  }

  bool enabled() const { return enabled_; }
  int num_slots() const { return num_slots_; }
  int ctx() const { return ctx_; }
  int slab_tokens() const { return slab_tokens_; }
  int pool_slabs() const { return pool_slabs_; }
  int free_slabs() const { return free_slabs_; }
  int slot_max_slabs() const { return slot_max_slabs_; }

  // StepModel::kv_* exact quantities (0 in fixed mode):
  int64_t pool_tokens() const { return enabled_ ? static_cast<int64_t>(pool_slabs_) * slab_tokens_ : 0; }
  int64_t free_tokens() const { return enabled_ ? static_cast<int64_t>(free_slabs_) * slab_tokens_ : 0; }
  int64_t held_tokens(int slot) const {
    if (!enabled_ || slot < 0 || slot >= num_slots_)
      return 0;
    return static_cast<int64_t>(slots_[static_cast<size_t>(slot)].num_slabs) * slab_tokens_;
  }

  int base_slab(int slot) const {
    if (!enabled_ || slot < 0 || slot >= num_slots_)
      return -1;
    return slots_[static_cast<size_t>(slot)].base_slab;
  }

  int num_slabs(int slot) const {
    if (!enabled_ || slot < 0 || slot >= num_slots_)
      return 0;
    return slots_[static_cast<size_t>(slot)].num_slabs;
  }

  bool allocated(int slot) const {
    return enabled_ && slot >= 0 && slot < num_slots_ && slots_[static_cast<size_t>(slot)].num_slabs > 0;
  }

  // Token offset into the flat DSA KV buffer on each card.
  // - Fixed mode: size_t(slot) * size_t(ctx_)
  // - Pooled mode: size_t(base_slab) * size_t(slab_tokens_) (throws if unallocated)
  size_t slot_base_tok(int slot) const {
    if (slot < 0 || slot >= num_slots_)
      throw std::out_of_range("SlabPool::slot_base_tok: slot out of range");
    if (!enabled_)
      return static_cast<size_t>(slot) * static_cast<size_t>(ctx_);
    const SlotState &st = slots_[static_cast<size_t>(slot)];
    if (st.num_slabs <= 0 || st.base_slab < 0)
      throw std::logic_error("SlabPool::slot_base_tok: slot is unallocated");
    return static_cast<size_t>(st.base_slab) * static_cast<size_t>(slab_tokens_);
  }

  // Reserve contiguous slabs for [0, target_tokens) on `slot`.
  // - target_tokens <= 0: no-op, returns {true, {}, 0}
  // - target_tokens > ctx_: returns {false, {}, 0} without mutating state
  // - Insufficient free slabs: returns {false, {}, 0} without mutating state
  SlabReserveResult reserve(int slot, int64_t target_tokens) {
    if (slot < 0 || slot >= num_slots_ || target_tokens > ctx_)
      return {false, {}, 0};
    if (!enabled_ || target_tokens <= 0)
      return {true, {}, 0};

    const int64_t needed64 = (target_tokens + slab_tokens_ - 1) / slab_tokens_;
    if (needed64 > slot_max_slabs_)
      return {false, {}, 0};
    const int needed = static_cast<int>(needed64);

    SlotState &st = slots_[static_cast<size_t>(slot)];
    const int cur_base = st.base_slab;
    const int cur_num = st.num_slabs;

    // Fast Path 1: Already sufficient
    if (needed <= cur_num)
      return {true, {}, 0};

    // Capacity check (only failure condition; Slow Path 4 is complete for all delta <= free_slabs_)
    const int delta = needed - cur_num;
    if (delta > free_slabs_)
      return {false, {}, 0};

    // Fast Path 2: In-place right-extension (zero copies, zero graph invalidation)
    if (cur_num > 0 && cur_base + needed <= pool_slabs_) {
      bool clear = true;
      for (int k = cur_base + cur_num; k < cur_base + needed; ++k) {
        if (owner_[static_cast<size_t>(k)] != -1) {
          clear = false;
          break;
        }
      }
      if (clear) {
        for (int k = cur_base + cur_num; k < cur_base + needed; ++k)
          owner_[static_cast<size_t>(k)] = static_cast<int8_t>(slot);
        st.num_slabs = needed;
        free_slabs_ -= delta;
        return {true, {}, 0};
      }
    }

    // Fast Path 3: Lowest-address free contiguous hole of length `needed`
    {
      int hole = -1;
      int run = 0;
      for (int i = 0; i < pool_slabs_; ++i) {
        if (owner_[static_cast<size_t>(i)] == -1) {
          if (++run == needed) {
            hole = i - needed + 1;
            break;
          }
        } else {
          run = 0;
        }
      }
      if (hole >= 0) {
        SlabReserveResult res;
        res.ok = true;
        if (cur_num > 0) {
          res.moves.push_back(SlabMove{cur_base, hole, cur_num, slot});
          for (int k = cur_base; k < cur_base + cur_num; ++k)
            owner_[static_cast<size_t>(k)] = -1;
        }
        for (int k = hole; k < hole + needed; ++k)
          owner_[static_cast<size_t>(k)] = static_cast<int8_t>(slot);
        st.base_slab = hole;
        st.num_slabs = needed;
        free_slabs_ -= delta;
        res.invalidated_slots = (1u << slot);
        return res;
      }
    }

    // Slow Path 4: Two-Sided Split Compaction (Zero Scratch VRAM, 100% Complete, Strictly Non-Overlapping)
    SlabReserveResult res;
    res.ok = true;
    if (cur_num == 0) {
      // Subcase 4a: Unallocated slot -> compact all occupied slots flush left to 0, place `slot` at tail.
      std::vector<int> occ;
      occ.reserve(static_cast<size_t>(num_slots_));
      for (int s = 0; s < num_slots_; ++s) {
        if (slots_[static_cast<size_t>(s)].num_slabs > 0)
          occ.push_back(s);
      }
      std::sort(occ.begin(), occ.end(), [&](int a, int b) {
        return slots_[static_cast<size_t>(a)].base_slab < slots_[static_cast<size_t>(b)].base_slab;
      });
      int cursor = 0;
      for (int s : occ) {
        auto &os = slots_[static_cast<size_t>(s)];
        if (cursor < os.base_slab) {
          emit_left_shift(os.base_slab, cursor, os.num_slabs, s, res.moves);
          res.invalidated_slots |= (1u << s);
        }
        os.base_slab = cursor;
        cursor += os.num_slabs;
      }
      st.base_slab = cursor;
      st.num_slabs = needed;
      free_slabs_ -= needed;
      res.invalidated_slots |= (1u << slot);
    } else {
      // Subcase 4b: Occupied slot -> pack L flush left to 0, pack R flush right to pool_slabs_,
      // then shift `slot` left to left_cursor (if needed) and extend to `needed`.
      std::vector<int> left_slots, right_slots;
      left_slots.reserve(static_cast<size_t>(num_slots_));
      right_slots.reserve(static_cast<size_t>(num_slots_));
      for (int s = 0; s < num_slots_; ++s) {
        if (s == slot || slots_[static_cast<size_t>(s)].num_slabs <= 0)
          continue;
        if (slots_[static_cast<size_t>(s)].base_slab < cur_base)
          left_slots.push_back(s);
        else
          right_slots.push_back(s);
      }
      std::sort(left_slots.begin(), left_slots.end(), [&](int a, int b) {
        return slots_[static_cast<size_t>(a)].base_slab < slots_[static_cast<size_t>(b)].base_slab;
      });
      std::sort(right_slots.begin(), right_slots.end(), [&](int a, int b) {
        return slots_[static_cast<size_t>(a)].base_slab > slots_[static_cast<size_t>(b)].base_slab;
      });

      int left_cursor = 0;
      for (int s : left_slots) {
        auto &os = slots_[static_cast<size_t>(s)];
        if (left_cursor < os.base_slab) {
          emit_left_shift(os.base_slab, left_cursor, os.num_slabs, s, res.moves);
          res.invalidated_slots |= (1u << s);
        }
        os.base_slab = left_cursor;
        left_cursor += os.num_slabs;
      }

      int right_cursor = pool_slabs_;
      for (int s : right_slots) {
        auto &os = slots_[static_cast<size_t>(s)];
        const int dst = right_cursor - os.num_slabs;
        if (dst > os.base_slab) {
          emit_right_shift(os.base_slab, dst, os.num_slabs, s, res.moves);
          res.invalidated_slots |= (1u << s);
        }
        os.base_slab = dst;
        right_cursor -= os.num_slabs;
      }

      if (left_cursor < cur_base) {
        emit_left_shift(cur_base, left_cursor, cur_num, slot, res.moves);
        res.invalidated_slots |= (1u << slot);
      }
      st.base_slab = left_cursor;
      st.num_slabs = needed;
      free_slabs_ -= delta;
    }

    // Rebuild owner_[] from finalized slot intervals.
    std::fill(owner_.begin(), owner_.end(), static_cast<int8_t>(-1));
    for (int s = 0; s < num_slots_; ++s) {
      const auto &os = slots_[static_cast<size_t>(s)];
      for (int k = os.base_slab; k < os.base_slab + os.num_slabs; ++k)
        owner_[static_cast<size_t>(k)] = static_cast<int8_t>(s);
    }
    return res;
  }

  // Release trailing slabs above ceil(target_tokens / slab_tokens_).
  // - target_tokens <= 0: delegates to release(slot).
  // - Never shrinks if ceil(target_tokens / slab_tokens_) >= num_slabs.
  // - Returns bitmask of invalidated slots (0 unless trimmed all the way to 0 slabs).
  uint32_t trim(int slot, int64_t target_tokens) {
    if (!enabled_ || slot < 0 || slot >= num_slots_)
      return 0;
    SlotState &st = slots_[static_cast<size_t>(slot)];
    if (st.num_slabs <= 0)
      return 0;
    if (target_tokens <= 0)
      return release(slot);
    const int64_t keep64 = (target_tokens + slab_tokens_ - 1) / slab_tokens_;
    if (keep64 >= st.num_slabs)
      return 0;
    const int keep = static_cast<int>(keep64);
    for (int k = st.base_slab + keep; k < st.base_slab + st.num_slabs; ++k)
      owner_[static_cast<size_t>(k)] = -1;
    free_slabs_ += (st.num_slabs - keep);
    st.num_slabs = keep;
    return 0;
  }

  // Release all slabs owned by `slot`.
  // - Returns (1u << slot) if slot held slabs (base_slab changed to -1), else 0.
  uint32_t release(int slot) {
    if (!enabled_ || slot < 0 || slot >= num_slots_)
      return 0;
    SlotState &st = slots_[static_cast<size_t>(slot)];
    if (st.num_slabs <= 0)
      return 0;
    for (int k = st.base_slab; k < st.base_slab + st.num_slabs; ++k)
      owner_[static_cast<size_t>(k)] = -1;
    free_slabs_ += st.num_slabs;
    st.base_slab = -1;
    st.num_slabs = 0;
    return (1u << slot);
  }

  // Debug / test self-check: verifies owner_[], free_slabs_, disjointness, and contiguity.
  bool verify_invariants() const {
    if (num_slots_ < 0 || num_slots_ > kMaxSlots)
      return false;
    if (static_cast<int>(slots_.size()) != num_slots_)
      return false;
    if (!enabled_) {
      if (pool_slabs_ != 0 || free_slabs_ != 0 || !owner_.empty())
        return false;
      for (const auto &st : slots_) {
        if (st.base_slab != -1 || st.num_slabs != 0)
          return false;
      }
      return true;
    }
    if (pool_slabs_ < slot_max_slabs_ || static_cast<int>(owner_.size()) != pool_slabs_)
      return false;
    if (free_slabs_ < 0 || free_slabs_ > pool_slabs_)
      return false;

    std::vector<int8_t> expected(static_cast<size_t>(pool_slabs_), static_cast<int8_t>(-1));
    int used = 0;
    for (int s = 0; s < num_slots_; ++s) {
      const auto &st = slots_[static_cast<size_t>(s)];
      if (st.num_slabs == 0) {
        if (st.base_slab != -1)
          return false;
        continue;
      }
      if (st.num_slabs < 0 || st.num_slabs > slot_max_slabs_)
        return false;
      if (st.base_slab < 0 || st.base_slab + st.num_slabs > pool_slabs_)
        return false;
      for (int k = st.base_slab; k < st.base_slab + st.num_slabs; ++k) {
        if (expected[static_cast<size_t>(k)] != -1)
          return false;
        expected[static_cast<size_t>(k)] = static_cast<int8_t>(s);
      }
      used += st.num_slabs;
    }
    if (used + free_slabs_ != pool_slabs_)
      return false;
    return expected == owner_;
  }

private:
  bool enabled_ = false;
  int num_slots_ = 0;
  int ctx_ = 0;
  int slab_tokens_ = kDefaultSlabTokens;
  int pool_slabs_ = 0;
  int free_slabs_ = 0;
  int slot_max_slabs_ = 0;
  std::vector<SlotState> slots_;  // [num_slots_]
  std::vector<int8_t> owner_;     // [pool_slabs_]: -1 if free, else owning slot in [0, num_slots_)
};

} // namespace xenithium::arch::nemochonk

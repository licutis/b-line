#pragma once
// B-Line v1.4.3 Lane D (#72): Pure-host policy & chunking helpers for shared multi-slot speculative drafting.
// Zero GPU/SYCL dependencies so both TpModel and host unit tests share the exact same invariants.

#include "xenithium/arch/nemochonk/arch.hpp"
#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <vector>

namespace xenithium::arch::nemochonk {

inline constexpr int kMaxMultiVerifyRows = kGpuSampleMaxRows; // 32 rows (TpGpuSampler + GDP tape + DFlash + small-MoE)
inline constexpr int kDsaTopK = 2048;

// Prototype 3 (llm-yyi.3): Slot-ID-agnostic & Option-2B-slab-agnostic per-replay descriptor for multi_graphs_
// (both step() n_seqs>=2 and verify()). Uploaded from host-pinned memory into S.multi_desc_d on every replay.
// Every field is naturally aligned with zero implicit compiler padding (exact 8 x 64 B = 512 B).
struct alignas(64) TpMultiStepDesc {
  uint64_t slot_base_tok[kMaxSlots];         // [0..127]   Option 2B slab base token offset per segment sg
  int32_t seg_slot[kMaxSlots];               // [128..191] slot ID in [0, num_slots) per segment sg
  int32_t pos[kMaxSlots];                    // [192..255] live starting KV position p0 per segment sg
  int32_t idx_bucket[kMaxSlots];             // [256..319] per-segment sparse index token ceiling (0 if dense)
  uint8_t row_slot[kMaxMultiVerifyRows];     // [320..351] slot ID per flat row r in [0, count)
  uint8_t seg_row0[kMaxSlots];               // [352..367] first flat row of segment sg
  uint8_t seg_rows[kMaxSlots];               // [368..383] live rows in segment sg
  uint8_t row_seg[kMaxMultiVerifyRows];      // [384..415] owning segment sg per flat row r in [0, count)
  uint8_t row_off[kMaxMultiVerifyRows];      // [416..447] local offset j = r - seg_row0[sg] per flat row r
  uint32_t row_sparse_mask;                  // [448..451] bit r in [0..31] == 1 iff flat row r is sparse
  uint16_t sparse_mask;                      // [452..453] bit sg in [0..15] == 1 iff segment sg is sparse
  uint8_t n_segs;                            // [454]      number of active segments in [2, 16]
  uint8_t count;                             // [455]      total flat rows in [2, 32]
  uint32_t _pad[14];                         // [456..511] pad to exact 8 x 64 B cache lines
};
static_assert(sizeof(TpMultiStepDesc) == 512, "TpMultiStepDesc exact 8-cache-line layout");
static_assert(sizeof(TpMultiStepDesc) <= 512, "TpMultiStepDesc <= 512 B budget");
static_assert(alignof(TpMultiStepDesc) == 64, "TpMultiStepDesc 64-byte aligned");
static_assert(offsetof(TpMultiStepDesc, slot_base_tok) == 0);
static_assert(offsetof(TpMultiStepDesc, seg_slot) == 128);
static_assert(offsetof(TpMultiStepDesc, pos) == 192);
static_assert(offsetof(TpMultiStepDesc, idx_bucket) == 256);
static_assert(offsetof(TpMultiStepDesc, row_slot) == 320);
static_assert(offsetof(TpMultiStepDesc, seg_row0) == 352);
static_assert(offsetof(TpMultiStepDesc, seg_rows) == 368);
static_assert(offsetof(TpMultiStepDesc, row_seg) == 384);
static_assert(offsetof(TpMultiStepDesc, row_off) == 416);
static_assert(offsetof(TpMultiStepDesc, row_sparse_mask) == 448);
static_assert(offsetof(TpMultiStepDesc, sparse_mask) == 452);

// Slot-ID-agnostic segment shape key for multi_graphs_ (encodes ONLY segment count + per-segment row counts).
struct SegRowsProfile {
  std::array<uint8_t, kMaxSlots> seg_rows{};
  uint8_t n_segs = 0;

  bool operator==(const SegRowsProfile &) const = default;
  auto operator<=>(const SegRowsProfile &) const = default;
};

inline SegRowsProfile make_seg_rows_profile(const int *seg_rows, int n_segs) {
  SegRowsProfile p{};
  const int n = std::clamp(n_segs, 0, kMaxSlots);
  p.n_segs = static_cast<uint8_t>(n);
  for (int k = 0; k < n; ++k)
    p.seg_rows[static_cast<size_t>(k)] = static_cast<uint8_t>(std::clamp(seg_rows[k], 0, 255));
  return p;
}

inline uint8_t make_multi_graph_flags(bool graft_on, bool need_tape, uint32_t parity) {
  return static_cast<uint8_t>((graft_on ? 4u : 0u) | (need_tape ? 2u : 0u) | (parity & 1u));
}

inline int parse_env_int_clamped(const char *val, int def_val, int lo, int hi) {
  if (!val || !*val)
    return def_val;
  return std::clamp(std::atoi(val), lo, hi);
}

// Single-entry LRU victim selection for multi_graphs_ (returns iterator to oldest entry).
template <class Map>
inline typename Map::iterator find_lru_victim(Map &cache) {
  auto victim = cache.begin();
  for (auto it = cache.begin(); it != cache.end(); ++it) {
    if (it->second.used < victim->second.used)
      victim = it;
  }
  return victim;
}

// Exact boolean env-var parser matching TpModel::env_flag (unset/empty -> def_val, "1" -> true, else -> false).
inline bool parse_env_flag(const char *val, bool def_val) {
  if (!val || !*val)
    return def_val;
  return std::string_view(val) == "1";
}

// Per-position DSA sparse indexer bucket (0 for dense pos < 2048, else power-of-2 in [4096, ctx] covering pos + 8).
inline int idx_bucket_for_pos(int pos, int ctx) {
  if (pos < kDsaTopK)
    return 0;
  int b = 4096;
  while (b < pos + 8 && b < ctx)
    b *= 2;
  return std::min(b, ctx);
}

// Lossless 4-bit code for idx_bucket_for_pos (0 = dense, 1..10 = 4096 << (code - 1) clamped to ctx).
inline uint8_t idx_bucket_code_for_pos(int pos, int ctx) {
  if (pos < kDsaTopK)
    return 0;
  uint8_t code = 1;
  int b = 4096;
  while (b < pos + 8 && b < ctx && code < 15) {
    b *= 2;
    ++code;
  }
  return code;
}

inline int idx_bucket_from_code(uint8_t code, int ctx) {
  if (code == 0)
    return 0;
  const int64_t b = int64_t(4096) << (code - 1);
  return static_cast<int>(std::min<int64_t>(b, ctx));
}

// Pack per-segment DSA indexer bucket codes for up to 16 segments into one uint64_t (4 bits/segment).
// Each sparse segment k (seg_pos[k] >= kDsaTopK) gets its OWN bucket from seg_pos[k] + seg_rows[k] - 1,
// avoiding launching 128K-sized grids for short slots sharing a batch with a long slot.
inline uint64_t pack_seg_buckets_sig(const int *seg_pos, const int *seg_rows, int n_segs, int ctx) {
  uint64_t sig = 0;
  const int n = std::clamp(n_segs, 0, kMaxSlots);
  for (int k = 0; k < n; ++k) {
    const int p0 = seg_pos[k];
    const int sr = std::max(1, seg_rows[k]);
    const uint8_t code = (p0 >= kDsaTopK) ? idx_bucket_code_for_pos(p0 + sr - 1, ctx) : 0u;
    sig |= (static_cast<uint64_t>(code & 0xFu) << (k * 4));
  }
  return sig;
}

inline int unpack_seg_bucket(uint64_t sig, int sg, int ctx) {
  if (sg < 0 || sg >= kMaxSlots)
    return 0;
  const uint8_t code = static_cast<uint8_t>((sig >> (sg * 4)) & 0xFu);
  return idx_bucket_from_code(code, ctx);
}

// Safe split-K selection for batched multi-slot 128-GRF DSA decode attention (always clamped to [1, max_splits]).
inline int multi_dsa_nsplit(int rows, bool any_sparse, bool all_single_seg, int env_nsplit, int max_splits = 16) {
  if (max_splits <= 1 || all_single_seg)
    return 1;
  if (env_nsplit > 0)
    return std::clamp(env_nsplit, 1, max_splits);
  const int def_ns = (rows >= 8) ? 8 : (any_sparse ? 16 : 8);
  return std::clamp(def_ns, 1, max_splits);
}

// Multi-slot GDP verify tape write predicate: skips the final row j == sr - 1 (-50% tape writes at sr == 2).
// Accept either keeps all sr rows (live slot state is already post-(sr-1)) or rolls back to j = accepted_n - 1 < sr - 1.
inline constexpr bool gdp_verify_writes_tape_row(int j, int sr) {
  return j >= 0 && (j + 1) < sr;
}

// Multi-slot GDP rollback tape row for segment starting at row r0 with sr rows and accepted_n in [1, sr].
// Returns -1 when no rollback is needed (accepted_n >= sr), else r0 + (accepted_n - 1).
inline constexpr int gdp_rollback_tape_row(int r0, int sr, int accepted_n) {
  if (accepted_n >= sr || accepted_n < 1)
    return -1;
  return r0 + (accepted_n - 1);
}

// Prototype 2 (llm-yyi.2): Pure-host small-M MoE overflow-splitting bin constants, tight worst-case bound,
// reference binner, and DenseL2 selection helper (shared by TpModel and standalone host tests).
inline constexpr int kNemoMoERoutes = 10;
inline constexpr int kSmallBinCap = 8;
inline constexpr int kSmallBinStride = 2 + kSmallBinCap; // 10: [live, local_expert, route0..route7]
inline constexpr int kSmallMoeHardMaxRows = 32;

// Exact tight worst-case bin count for rows tokens (top-10 distinct experts/token) over ne local experts
// when each expert splits into ceil(count / 8) bins: min(rows * 10, floor((rows * 10 + 7 * ne) / 8)).
inline constexpr int small_moe_max_bins(int rows, int ne) {
  if (rows <= 0 || ne <= 0)
    return 0;
  const int routes = rows * kNemoMoERoutes;
  return std::min(routes, (routes + (kSmallBinCap - 1) * ne) / kSmallBinCap);
}

// Pure-host mirror of k_route_top10_and_bin_small's overflow-splitting binning phase.
// r_ids: [rows * 10] global expert IDs (e.g. -1 or 0..511); writes bins[0] = total_bins,
// bins[1 + b*10 + 0] = live in 1..8, bins[1 + b*10 + 1] = local_expert, bins[1 + b*10 + 2..2+live-1] = flat route IDs.
inline void small_moe_bin_host_ref(const int *r_ids, int rows, int e0, int ne, std::vector<int> &bins) {
  std::vector<int> counts(static_cast<size_t>(ne), 0);
  for (int row = 0; row < rows; ++row) {
    for (int lane = 0; lane < kNemoMoERoutes; ++lane) {
      const int eid = r_ids[row * kNemoMoERoutes + lane];
      if (eid >= e0 && eid < e0 + ne)
        ++counts[static_cast<size_t>(eid - e0)];
    }
  }
  std::vector<int> base(static_cast<size_t>(ne), 0);
  int total_bins = 0;
  for (int le = 0; le < ne; ++le) {
    const int c = counts[static_cast<size_t>(le)];
    if (c <= 0)
      continue;
    base[static_cast<size_t>(le)] = total_bins;
    total_bins += (c + kSmallBinCap - 1) / kSmallBinCap;
  }
  bins.assign(static_cast<size_t>(1 + total_bins * kSmallBinStride), 0);
  bins[0] = total_bins;
  for (int le = 0; le < ne; ++le) {
    const int c = counts[static_cast<size_t>(le)];
    if (c <= 0)
      continue;
    const int nb = (c + kSmallBinCap - 1) / kSmallBinCap;
    const int b0 = base[static_cast<size_t>(le)];
    for (int k = 0; k < nb; ++k) {
      const int rem = c - k * kSmallBinCap;
      const int lv = rem < kSmallBinCap ? rem : kSmallBinCap;
      bins[static_cast<size_t>(1 + (b0 + k) * kSmallBinStride + 0)] = lv;
      bins[static_cast<size_t>(1 + (b0 + k) * kSmallBinStride + 1)] = le;
    }
    counts[static_cast<size_t>(le)] = 0;
  }
  for (int row = 0; row < rows; ++row) {
    for (int lane = 0; lane < kNemoMoERoutes; ++lane) {
      const int eid = r_ids[row * kNemoMoERoutes + lane];
      if (eid >= e0 && eid < e0 + ne) {
        const int le = eid - e0;
        const int pos = counts[static_cast<size_t>(le)]++;
        const int sub_bin = pos >> 3;
        const int sub_slot = pos & 7;
        bins[static_cast<size_t>(1 + (base[static_cast<size_t>(le)] + sub_bin) * kSmallBinStride + 2 + sub_slot)] =
            row * kNemoMoERoutes + lane;
      }
    }
  }
}

// Pure-host DenseL2 mode selector matching TpModel::run_mat_bf16 / run_mat_bf16_sqrelu:
// returns 0 = keep, 1 = stream (rows <= 8), 2 = stream32 (rows in 9..dense_stream_max_rows).
inline constexpr int select_nemo_dense_l2_mode(bool prefill, int rows, bool allow_stream, bool dense_stream,
                                               int dense_stream_max_rows) {
  if (prefill || !allow_stream || !dense_stream || rows < 1 || rows > dense_stream_max_rows)
    return 0;
  return (rows <= 8) ? 1 : 2;
}

// Pure-host small-MoE / fused-SQRELU dispatch predicate matching submit_card_ffn_pre.
inline constexpr bool use_nemo_small_moe(bool prefill, bool ep_verify_small, int rows, int ep_verify_min_rows,
                                         int small_moe_max_rows, bool all_mxfp4) {
  return !prefill && ep_verify_small && all_mxfp4 && rows >= ep_verify_min_rows && rows <= small_moe_max_rows;
}

inline constexpr bool use_nemo_fused_sqrelu(bool prefill, bool fuse_sqrelu, int rows, int small_moe_max_rows,
                                            int np, int k) {
  return fuse_sqrelu && !prefill && rows >= 1 && rows <= small_moe_max_rows && (np % 16) == 0 && (k % 128) == 0;
}

// Adaptive per-slot draft depth for concurrent multi-slot speculative decoding (#72).
// - C == 1: untouched at base_depth (preserves single-slot SYCL graph fast path).
// - C >= 2: caps depth so C * (1 + depth) <= multi_row_cap (default 16).
// - multi_row_cap <= 0: disables multi-slot drafting (forces plain 1-row fallback for A/B testing).
inline int multi_slot_draft_depth(int base_depth, int sequences, int num_slots,
                                  int multi_row_cap = kMaxMultiVerifyRows) {
  if (base_depth <= 0 || sequences < 1)
    return 0;
  if (sequences == 1)
    return base_depth;
  if (multi_row_cap <= 0 || sequences > num_slots || sequences > kMaxSlots || sequences > multi_row_cap)
    return 0;
  const int cap_d = (multi_row_cap / sequences) - 1;
  return std::max(0, std::min(base_depth, cap_d));
}

struct DFlashBatchChunk {
  std::vector<int> seg_idx; // indices into the caller's segment arrays
  int ctx_rows = 0;         // max keep[s] over seg_idx (passed as ctx_rows to DFlash::pass)
};

// Partition a group of segments sharing the same block_rows (0 for context-only, 2..row_cap for drafting)
// into minimal DFlash::pass chunks that strictly satisfy all DFlash::pass preconditions:
//   1) chunk.size() <= max_segs
//   2) chunk.size() * ctx_rows <= row_cap
//   3) block_rows == 0 || chunk.size() * block_rows <= row_cap
//   4) For every s in chunk: p0[s] + ctx_rows <= ctx
//      and (block_rows == 0 || p0[s] + keep[s] + block_rows <= ctx)
// Precondition on caller: every s in group satisfies p0[s] + keep[s] <= ctx
// and (block_rows == 0 || p0[s] + keep[s] + block_rows <= ctx).
inline std::vector<DFlashBatchChunk> plan_dflash_chunks(const std::vector<int> &group,
                                                        const std::vector<int> &p0,
                                                        const std::vector<int> &keep,
                                                        int block_rows, int ctx,
                                                        int row_cap = kMaxMultiVerifyRows,
                                                        int max_segs = 64) {
  std::vector<DFlashBatchChunk> chunks;
  if (group.empty())
    return chunks;
  const int max_by_block = (block_rows > 0) ? std::max(1, row_cap / block_rows) : max_segs;
  const int seg_limit = std::max(1, std::min(max_segs, max_by_block));

  DFlashBatchChunk cur;
  for (int s : group) {
    const int k_s = keep[static_cast<size_t>(s)];
    const int cand_n = static_cast<int>(cur.seg_idx.size()) + 1;
    const int cand_r = std::max(cur.ctx_rows, k_s);
    bool fits = !cur.seg_idx.empty() && cand_n <= seg_limit && cand_n * cand_r <= row_cap;
    if (fits) {
      if (p0[static_cast<size_t>(s)] + cand_r > ctx ||
          (block_rows > 0 && p0[static_cast<size_t>(s)] + k_s + block_rows > ctx))
        fits = false;
      else if (cand_r > cur.ctx_rows) {
        for (int prev : cur.seg_idx) {
          if (p0[static_cast<size_t>(prev)] + cand_r > ctx) {
            fits = false;
            break;
          }
        }
      }
    }
    if (fits) {
      cur.seg_idx.push_back(s);
      cur.ctx_rows = cand_r;
    } else {
      if (!cur.seg_idx.empty())
        chunks.push_back(std::move(cur));
      cur = DFlashBatchChunk{{s}, k_s};
    }
  }
  if (!cur.seg_idx.empty())
    chunks.push_back(std::move(cur));
  return chunks;
}

// Lossless signature encoding (n_segs in 0..16, seg_slot[k] in 0..15, seg_rows[k] in 1..16)
// for multi-slot verify SYCL graph keys. Each segment k uses 8 bits:
//   high nibble [7:4] = seg_slot[k] & 0xF (0..15)
//   low  nibble [3:0] = (seg_rows[k] - 1) & 0xF (0..15 -> 1..16 rows)
// Segments 0..7 pack into `lo`, segments 8..15 pack into `hi`.
struct SlotRowsSig {
  uint64_t lo = 0;
  uint64_t hi = 0;
  uint8_t n_segs = 0;

  bool operator==(const SlotRowsSig &) const = default;
  auto operator<=>(const SlotRowsSig &) const = default;
};

inline SlotRowsSig pack_slot_rows_sig(const int *seg_slot, const int *seg_rows, int n_segs) {
  SlotRowsSig sig{};
  const int n = std::clamp(n_segs, 0, kMaxSlots);
  sig.n_segs = static_cast<uint8_t>(n);
  for (int k = 0; k < n; ++k) {
    const uint64_t byte = (static_cast<uint64_t>(seg_slot[k] & 0xF) << 4) |
                          static_cast<uint64_t>((seg_rows[k] - 1) & 0xF);
    if (k < 8)
      sig.lo |= (byte << (k * 8));
    else
      sig.hi |= (byte << ((k - 8) * 8));
  }
  return sig;
}

// Returns true iff `sig` references `slot` in any segment k in [0, sig.n_segs).
// Used for selective `multi_graphs_` invalidation when a slot's KV slab base changes.
inline bool slot_rows_sig_uses_slot(const SlotRowsSig &sig, int slot) {
  if (slot < 0 || slot >= kMaxSlots)
    return false;
  const uint8_t target = static_cast<uint8_t>(slot & 0xF);
  for (int k = 0; k < static_cast<int>(sig.n_segs); ++k) {
    const uint64_t word = (k < 8) ? sig.lo : sig.hi;
    const uint8_t byte = static_cast<uint8_t>((word >> ((k & 7) * 8)) & 0xFFu);
    if ((byte >> 4) == target)
      return true;
  }
  return false;
}

} // namespace xenithium::arch::nemochonk

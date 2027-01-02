// SPDX-License-Identifier: Apache-2.0
// Where each slot's KV rows sit in a pool the slots share (--kv-pool-tokens). Host-only bookkeeping: tp_model.cpp does
// the copies.
//
// A slot holds one contiguous range, so the kernels keep addressing row p as base + p. It starts at a home of its own
// (slot * pool / slots, the layout without a pool), grows into the free rows behind it, and moves only when another
// slot's range is in the way: to the widest gap, or, when no gap holds it, after all ranges were spread out again.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace xenithium::nemochonk {

struct KvMove {
  int64_t from = 0, to = 0, tokens = 0;  // the ranges may overlap
};

class KvPool {
public:
  static constexpr int64_t kPage = 1024;  // tokens; the graphs' index scan and the kernels want bases of a multiple of 16
  KvPool() = default;
  KvPool(int slots, int64_t context, int64_t tokens)
      : context_(context), tokens_(tokens / kPage * kPage), base_(size_t(slots)), held_(size_t(slots)) {
    for (int s = 0; s < slots; ++s) base_[size_t(s)] = home(s);
  }
  bool on() const { return tokens_ > 0; }
  int64_t tokens() const { return tokens_; }
  int64_t base(int s) const { return base_[size_t(s)]; }
  int64_t held(int s) const { return held_[size_t(s)]; }
  int64_t free() const {
    int64_t n = tokens_;
    for (int64_t h : held_) n -= h;
    return n;
  }
  void trim(int s, int64_t n) { held_[size_t(s)] = std::min(held_[size_t(s)], up(n)); }

  // Rows [0, n) for slot s. false = the pool is short, nothing changed. The caller runs `moves` in order.
  bool reserve(int s, int64_t n, std::vector<KvMove> &moves) {
    const int64_t want = up(std::min(n, context_)), have = held_[size_t(s)];
    if (want <= have) return true;
    if (want - have > free()) return false;
    std::vector<int> order;  // the other ranges, low to high
    for (int o = 0; o < int(held_.size()); ++o)
      if (o != s && held_[size_t(o)] > 0) order.push_back(o);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return base(a) < base(b); });
    int64_t at = -1, widest = 0, end = 0;
    const int64_t stay = have > 0 ? base(s) : home(s);
    for (size_t i = 0; i <= order.size(); ++i) {
      const int64_t next = i < order.size() ? base(order[i]) : tokens_;
      if (stay >= end && stay + want <= next) {
        at = stay;
        break;
      }
      if (next - end >= want && next - end > widest) widest = next - end, at = end;
      if (i < order.size()) end = next + held(order[i]);
    }
    if (at < 0) {
      spread(s, want, order, moves);
    } else {
      if (have > 0 && at != stay) moves.push_back({stay, at, have});
      base_[size_t(s)] = at;
    }
    held_[size_t(s)] = want;
    return true;
  }

private:
  static int64_t up(int64_t n) { return (std::max<int64_t>(0, n) + kPage - 1) / kPage * kPage; }
  int64_t home(int s) const { return tokens_ / int64_t(held_.size()) * s / kPage * kPage; }

  // Every range in its present order. When enough free rows remain for >= 1 page per slot, share them evenly behind
  // each range; when near-full (gap == 0), split-compact around growing slot `s` (left-pack before `s`, right-pack
  // after `s`) so `s` receives all remaining free rows contiguously behind it instead of thrashing every page.
  void spread(int s, int64_t want, std::vector<int> &order, std::vector<KvMove> &moves) {
    auto pos = order.end();
    if (held(s) > 0) pos = std::find_if(order.begin(), order.end(), [&](int o) { return base(o) > base(s); });
    const size_t s_idx = static_cast<size_t>(pos - order.begin());
    order.insert(pos, s);
    int64_t sum = 0;
    for (int o : order) sum += o == s ? want : held(o);
    const int64_t gap = (tokens_ - sum) / int64_t(order.size()) / kPage * kPage;
    std::vector<int64_t> to(order.size(), 0);
    if (gap > 0) {
      int64_t at = 0;
      for (size_t i = 0; i < order.size(); ++i) {
        to[i] = at;
        at += (order[i] == s ? want : held(order[i])) + gap;
      }
    } else {
      int64_t left = 0;
      for (size_t i = 0; i < s_idx; ++i) {
        to[i] = left;
        left += held(order[i]);
      }
      to[s_idx] = left;
      int64_t right = tokens_;
      for (size_t i = order.size(); i-- > s_idx + 1;) {
        right -= held(order[i]);
        to[i] = right;
      }
    }
    // Those that go down, low to high, then those that go up, high to low: none lands on rows still to be moved.
    for (size_t i = 0; i < order.size(); ++i)
      if (held(order[i]) > 0 && to[i] < base(order[i])) moves.push_back({base(order[i]), to[i], held(order[i])});
    for (size_t i = order.size(); i-- > 0;)
      if (held(order[i]) > 0 && to[i] > base(order[i])) moves.push_back({base(order[i]), to[i], held(order[i])});
    for (size_t i = 0; i < order.size(); ++i) base_[size_t(order[i])] = to[i];
  }

  int64_t context_ = 0, tokens_ = 0;
  std::vector<int64_t> base_, held_;
};

} // namespace xenithium::nemochonk

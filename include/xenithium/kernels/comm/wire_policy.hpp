#pragma once
// Prototype 4 (llm-yyi.4): Pure-CPU host policy & reference helpers for P2P wire / fused AR+mHC / HcPairNorm i8.
// Zero SYCL / GPU dependencies so both device kernels and pure-host unit tests share the exact same invariants.

#include "xenithium/kernels/rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace xenithium::kernels {

inline constexpr int kPairRows = kMaxRows;  // rows a decode step can carry (rows.hpp): the inbox layout

// A flag in a wire's spin_backoff: every slot this card polls lies in its own memory (never set on a host-staged fabric).
// Its uncached loads see the peer's stores without the system fence, which costs a few us per hop; the fence stays wherever the flag is not set.
inline constexpr uint32_t kWireLocalSlots = 1u << 31;

// A wire's spin_backoff as a pause in GT cycles (without the flag); `none` where it is 0.
inline constexpr uint32_t wire_pause(uint32_t spin_backoff, uint32_t none) {
  const uint32_t p = spin_backoff & ~kWireLocalSlots;
  return p ? p : none;
}
static_assert(wire_pause(0u, 64u) == 64u);
static_assert(wire_pause(kWireLocalSlots, 64u) == 64u);
static_assert(wire_pause(kWireLocalSlots | 256u, 64u) == 256u);
static_assert(wire_pause(512u, 64u) == 512u);

// Pure-host gate for fence-free local VRAM mailbox polling (kWireLocalSlots).
// Safe ONLY when every polled inbox lies in local card VRAM (all_direct_peer == true; NEVER on host-staged
// or TP4 hybrid where hop-2 inbox lives in host-pinned RAM). Default ON when XEN_WIRE_LOCAL_SLOTS is unset/empty.
inline bool wire_local_slots_enabled(bool all_direct_peer, const char *env_val) {
  if (!all_direct_peer) return false;
  if (!env_val || !*env_val) return true;
  const std::string_view sv(env_val);
  return sv != "0" && sv != "off" && sv != "false";
}

inline uint32_t wire_spin_backoff(uint32_t base_backoff, bool all_direct_peer, const char *env_val) {
  return base_backoff | (wire_local_slots_enabled(all_direct_peer, env_val) ? kWireLocalSlots : 0u);
}

// HcPairNorm i8 env kill-switch (XEN_HC_PAIR_NORM_I8, default ON) and WIRE_FMT selector (0=fp32, 1=bf16, 2=i8).
inline bool hc_pair_norm_i8_enabled(const char *env_val) {
  if (!env_val || !*env_val) return true;
  const std::string_view sv(env_val);
  return sv != "0" && sv != "off" && sv != "false";
}
inline constexpr int hc_pair_norm_wire_fmt(bool i8, bool bf16) { return i8 ? 2 : (bf16 ? 1 : 0); }

namespace nemo_ar_mhc {

inline constexpr int kNemoDim = 3072;
inline constexpr int kNemoLatent = 768;
inline constexpr int kNemoMoeArN = kNemoDim + kNemoLatent; // 3840 (15 x 256, 30 x 128)
inline constexpr int kNemoArMaxRows = 32;
inline constexpr float kNemoEps = 1e-6f;
static_assert(kNemoDim % 128 == 0 && kNemoLatent % 128 == 0 && kNemoMoeArN % 256 == 0, "exact ESIMD alignment");
static_assert(kNemoArMaxRows <= kPairRows, "kNemoArMaxRows must fit kPairRows");

inline bool nemo_fused_ar_mhc_enabled(const char *env_val) {
  if (!env_val || !*env_val) return true;
  const std::string_view sv(env_val);
  return sv != "0" && sv != "off" && sv != "false";
}

// Pure-host bit-exact reference for mail::exchange_i8's per-32-col quantization + bf16 scale + dequant sum.
inline float bf16_round_host(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, sizeof(u));
  if ((u & 0x7fffffffu) <= 0x7f800000u) {
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
  }
  float r = 0.f;
  std::memcpy(&r, &u, sizeof(r));
  return r;
}

inline void nemo_i8_exchange_group32_host_ref(const float *a32, const float *b32, float *out32) {
  auto quant_side = [](const float *v, float *deq) {
    float amax = 0.f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(v[i]));
    const float sb = bf16_round_host(amax * (1.f / 127.f));
    const float sc = sb > 0.f ? sb : 1.f;
    const float inv = 1.f / sc;
    for (int i = 0; i < 32; ++i) {
      float q = std::nearbyint(v[i] * inv);
      q = std::clamp(q, -127.f, 127.f);
      const uint8_t code = static_cast<uint8_t>(static_cast<int>(q) + 127);
      deq[i] = static_cast<float>(static_cast<int>(code) - 127) * sc;
    }
  };
  float da[32], db[32];
  quant_side(a32, da);
  quant_side(b32, db);
  for (int i = 0; i < 32; ++i) out32[i] = bf16_round_host(da[i] + db[i]);
}

}  // namespace nemo_ar_mhc
}  // namespace xenithium::kernels

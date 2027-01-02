// SPDX-License-Identifier: Apache-2.0
// Host unit test: vit_attention_cpu (AVX2+FMA where the CPU has it) matches the scalar reference; prints both times.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "xenithium/kernels/encoder/vit_cpu_attention.hpp"

namespace {

namespace xk = xenithium::kernels;

uint32_t rng_state = 0x12345678u;
float next_f32() {  // [-0.5, 0.5)
  rng_state ^= rng_state << 13;
  rng_state ^= rng_state >> 17;
  rng_state ^= rng_state << 5;
  return static_cast<float>(static_cast<int32_t>(rng_state >> 8) - (1 << 23)) / static_cast<float>(1 << 24);
}

int g_checks = 0, g_failed = 0;

float g_worst_ref = 0.0f, g_worst_got = 0.0f;  // largest errors of both versions in the peaked cases

// The same attention in double precision. Returns the largest sum |q k| * scale, which bounds the rounding error of a score.
double exact_attention(int seq, int heads, int hd, const float *qkv, float scale, std::vector<double> &o) {
  const size_t d = static_cast<size_t>(heads) * hd;
  std::vector<double> s(static_cast<size_t>(seq));
  double largest = 0.0;
  o.assign(static_cast<size_t>(seq) * d, 0.0);
  for (int qi = 0; qi < seq; ++qi)
    for (int h = 0; h < heads; ++h) {
      const float *q = qkv + 3 * d * qi + static_cast<size_t>(h) * hd;
      double mx = -1e300, sum = 0.0;
      for (int ki = 0; ki < seq; ++ki) {
        const float *k = qkv + 3 * d * ki + d + static_cast<size_t>(h) * hd;
        double dot = 0.0, mag = 0.0;
        for (int c = 0; c < hd; ++c) {
          const double p = static_cast<double>(q[c]) * k[c];
          dot += p;
          mag += std::fabs(p);
        }
        s[static_cast<size_t>(ki)] = dot * scale;
        mx = std::max(mx, dot * scale);
        largest = std::max(largest, mag * scale);
      }
      for (double &x : s) sum += (x = std::exp(x - mx));
      for (int ki = 0; ki < seq; ++ki) {
        const float *v = qkv + 3 * d * ki + 2 * d + static_cast<size_t>(h) * hd;
        for (int c = 0; c < hd; ++c) o[d * qi + static_cast<size_t>(h) * hd + c] += s[static_cast<size_t>(ki)] / sum * v[c];
      }
    }
  return largest;
}

// gain scales q and k: 1 gives a flat softmax, large values a peaked one (scores far below the maximum underflow).
// Large scores carry a larger absolute rounding error into exp, in every float version, so the limit grows with them.
void check_case(int seq, int heads, int hd, int nt, float gain) {
  const size_t d = static_cast<size_t>(heads) * hd, n = static_cast<size_t>(seq) * d;
  constexpr size_t kGuard = 32;
  constexpr float kMark = 12.34f;
  std::vector<float> qkv(3 * n);
  for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = next_f32() * (i / d % 3 == 2 ? 1.0f : gain);
  std::vector<float> ref(n + kGuard, kMark), got(n + kGuard, kMark);
  std::vector<double> exact;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const double largest = exact_attention(seq, heads, hd, qkv.data(), scale, exact);
  xk::vit_attention_cpu_scalar(seq, heads, hd, qkv.data(), scale, ref.data(), nt);
  xk::vit_attention_cpu(seq, heads, hd, qkv.data(), scale, got.data(), nt);
  const float limit = static_cast<float>(1e-5 + 2.0 * 1.1920929e-7 * largest);
  float err_ref = 0.0f, err_got = 0.0f;
  bool finite = true;
  for (size_t i = 0; i < n; ++i) {
    uint32_t bits;  // not std::isfinite: fast maths may assume it is always true
    std::memcpy(&bits, &got[i], sizeof(bits));
    finite = finite && (bits & 0x7f800000u) != 0x7f800000u;
    err_ref = std::max(err_ref, static_cast<float>(std::fabs(exact[i] - ref[i])));
    err_got = std::max(err_got, static_cast<float>(std::fabs(exact[i] - got[i])));
  }
  for (size_t i = n; i < n + kGuard; ++i)
    if (got[i] != kMark) err_got = 1e9f;
  if (gain > 8.0f) {
    g_worst_ref = std::max(g_worst_ref, err_ref);
    g_worst_got = std::max(g_worst_got, err_got);
  }
  ++g_checks;
  if (!finite || !(err_got < limit)) {
    ++g_failed;
    std::fprintf(stderr, "FAIL seq=%d heads=%d hd=%d nt=%d gain=%g error=%g (scalar %g) limit=%g finite=%d\n", seq, heads, hd, nt,
                 static_cast<double>(gain), static_cast<double>(err_got), static_cast<double>(err_ref), static_cast<double>(limit), finite);
  }
}

constexpr int kThreads = 6;

double seconds(void (*fn)(int, int, int, const float *, float, float *, int), int seq, const std::vector<float> &qkv, std::vector<float> &o) {
  const auto t0 = std::chrono::steady_clock::now();
  fn(seq, 16, 128, qkv.data(), 1.0f / std::sqrt(128.0f), o.data(), kThreads);
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

int main(int argc, char **argv) {
  for (int seq : {1, 5, 6, 7, 15, 16, 17, 23, 24, 25, 49, 255, 256, 257, 530})
    for (int hd : {2, 16, 20, 128})
      for (float gain : {1.0f, 8.0f, 60.0f}) check_case(seq, seq % 2 ? 3 : 2, hd, seq % 3 ? 4 : 1, gain);
  check_case(1100, 4, 128, 8, 8.0f);

  // The shape of Pixtral's encoder, 1,024 patches unless given; times are printed, not judged.
  const int seq = argc > 1 ? std::max(1, std::atoi(argv[1])) : 1024;
  std::vector<float> qkv(static_cast<size_t>(seq) * 3 * 2048), a(static_cast<size_t>(seq) * 2048), b(a.size());
  for (float &v : qkv) v = next_f32();
  const double ts = seconds(&xk::vit_attention_cpu_scalar, seq, qkv, a), tn = seconds(&xk::vit_attention_cpu, seq, qkv, b);
  float diff = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::fabs(a[i] - b[i]));
  std::printf("seq=%d heads=16 hd=128, %d threads: scalar %.1f ms, vit_attention_cpu %.1f ms (%.1fx), largest difference %g\n", seq, kThreads,
              ts * 1e3, tn * 1e3, ts / tn, static_cast<double>(diff));
  std::printf("peaked cases, largest error against double precision: scalar %g, vit_attention_cpu %g\n", static_cast<double>(g_worst_ref),
              static_cast<double>(g_worst_got));
  std::printf("vit-cpu-attention-host: %d checks, %d failed\n", g_checks, g_failed);
  return g_failed ? 1 : 0;
}

// SPDX-License-Identifier: Apache-2.0
// Pure-host full (bidirectional) softmax attention for vision encoders that run on the CPU (Apache-2.0; see LICENSE, NOTICE).
// The portable scalar reference walks the interleaved q/k/v rows once per query, so every query reads the whole
// sequence from DRAM and the time grows with the square of the patch count. The AVX2+FMA kernel packs k and v of one
// head into contiguous panels and computes a tile of queries at a time, so the panels stay in L1/L2.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <thread>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && !defined(__SYCL_DEVICE_ONLY__)
#define XENITHIUM_VIT_ATTN_X86_AVX2_DISPATCH 1
#include <immintrin.h>
#else
#define XENITHIUM_VIT_ATTN_X86_AVX2_DISPATCH 0
#endif

namespace xenithium::kernels {

// Runs fn(task) for 0 <= task < ntasks; tasks are handed out one by one (P and E cores finish at different speeds).
template <class Fn>
inline void vit_attn_parallel(int ntasks, int nthreads, const Fn &fn) {
  std::atomic<int> next{0};
  auto worker = [&]() {
    for (int t = next.fetch_add(1, std::memory_order_relaxed); t < ntasks; t = next.fetch_add(1, std::memory_order_relaxed)) fn(t);
  };
  const int nt = std::max(1, std::min(nthreads, ntasks));
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(nt - 1));
  for (int t = 1; t < nt; ++t) threads.emplace_back(worker);
  worker();
  for (auto &th : threads) th.join();
}

// qkv: [seq][3][heads][hd], o: [seq][heads][hd]; o = softmax(q k^T * scale) v per head. o must not overlap qkv.
inline void vit_attention_cpu_scalar(int seq, int heads, int hd, const float *qkv, float scale, float *o, int nthreads) {
  if (seq <= 0 || heads <= 0 || hd <= 0) return;
  const size_t d = static_cast<size_t>(heads) * hd, stride = 3 * d;
  vit_attn_parallel(seq, nthreads, [&](int qi) {
    std::vector<float> scores(static_cast<size_t>(seq));
    for (int h = 0; h < heads; ++h) {
      const size_t ho = static_cast<size_t>(h) * hd;
      const float *q = qkv + static_cast<size_t>(qi) * stride + ho;
      float mx = std::numeric_limits<float>::lowest();
      for (int ki = 0; ki < seq; ++ki) {
        const float *k = qkv + static_cast<size_t>(ki) * stride + d + ho;
        float dot = 0.0f;
        for (int c = 0; c < hd; ++c) dot += q[c] * k[c];
        scores[static_cast<size_t>(ki)] = dot * scale;
        mx = std::max(mx, dot * scale);
      }
      float sum = 0.0f;
      for (float &s : scores) {
        s = std::exp(s - mx);
        sum += s;
      }
      const float inv = 1.0f / sum;
      float *out = o + static_cast<size_t>(qi) * d + ho;
      std::fill(out, out + hd, 0.0f);
      for (int ki = 0; ki < seq; ++ki) {
        const float p = scores[static_cast<size_t>(ki)] * inv;
        const float *v = qkv + static_cast<size_t>(ki) * stride + 2 * d + ho;
        for (int c = 0; c < hd; ++c) out[c] += p * v[c];
      }
    }
  });
}

#if XENITHIUM_VIT_ATTN_X86_AVX2_DISPATCH
constexpr int kVitAttnW = 16;    // floats per panel line: two AVX2 registers
constexpr int kVitAttnNR = 6;    // queries per microkernel call: 12 accumulators of the 16 registers
constexpr int kVitAttnQB = 24;   // queries per tile; its scores (24 x seq floats) fit L2 up to 1540 x 1540 pixels
constexpr int kVitAttnKB = 256;  // positions per value block: a 16 KiB panel piece stays in L1

// exp(x) for x <= 0 (Cephes expf polynomial, relative error about 1e-7); below the smallest normal float it stays there.
__attribute__((target("avx2,fma"))) inline void vit_attn_exp_row_avx2(float *s, int n, float mx, float *sum_out) {
  const __m256 vmx = _mm256_set1_ps(mx), lo = _mm256_set1_ps(-87.33654f), one = _mm256_set1_ps(1.0f);
  const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
  const __m256 ln2_hi = _mm256_set1_ps(0.693359375f), ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
  __m256 sum = _mm256_setzero_ps();
  for (int i = 0; i < n; i += 8) {
    const __m256 x = _mm256_max_ps(_mm256_sub_ps(_mm256_loadu_ps(s + i), vmx), lo);
    const __m256 e = _mm256_round_ps(_mm256_mul_ps(x, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(e, ln2_hi, x);
    r = _mm256_fnmadd_ps(e, ln2_lo, r);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(_mm256_mul_ps(y, r), r, _mm256_add_ps(r, one));
    const __m256i pw = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(e), _mm256_set1_epi32(127)), 23);
    y = _mm256_mul_ps(y, _mm256_castsi256_ps(pw));
    _mm256_storeu_ps(s + i, y);
    sum = _mm256_add_ps(sum, y);
  }
  alignas(32) float t[8];
  _mm256_store_ps(t, sum);
  *sum_out = ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]));
}

__attribute__((target("avx2,fma"))) inline float vit_attn_max_avx2(const float *s, int n) {
  __m256 m = _mm256_loadu_ps(s);
  for (int i = 8; i < n; i += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(s + i));
  alignas(32) float t[8];
  _mm256_store_ps(t, m);
  return *std::max_element(t, t + 8);
}

// scores[NR][16] = q[NR][hd] . panel[hd][16] * scale
template <int NR>
__attribute__((target("avx2,fma"))) inline void vit_attn_scores_avx2(int hd, const float *q, size_t q_stride, const float *panel,
                                                                     float scale, float *s, size_t s_stride) {
  __m256 a[NR], b[NR];
  for (int i = 0; i < NR; ++i) a[i] = b[i] = _mm256_setzero_ps();
  for (int c = 0; c < hd; ++c) {
    const __m256 k0 = _mm256_loadu_ps(panel + static_cast<size_t>(c) * kVitAttnW);
    const __m256 k1 = _mm256_loadu_ps(panel + static_cast<size_t>(c) * kVitAttnW + 8);
    for (int i = 0; i < NR; ++i) {
      const __m256 qv = _mm256_broadcast_ss(q + static_cast<size_t>(i) * q_stride + c);
      a[i] = _mm256_fmadd_ps(qv, k0, a[i]);
      b[i] = _mm256_fmadd_ps(qv, k1, b[i]);
    }
  }
  const __m256 sc = _mm256_set1_ps(scale);
  for (int i = 0; i < NR; ++i) {
    _mm256_storeu_ps(s + static_cast<size_t>(i) * s_stride, _mm256_mul_ps(a[i], sc));
    _mm256_storeu_ps(s + static_cast<size_t>(i) * s_stride + 8, _mm256_mul_ps(b[i], sc));
  }
}

// acc[NR][16] += p[NR][len] . panel[len][16]
template <int NR>
__attribute__((target("avx2,fma"))) inline void vit_attn_values_avx2(int len, const float *p, size_t p_stride, const float *panel,
                                                                     float *acc, size_t acc_stride) {
  __m256 a[NR], b[NR];
  for (int i = 0; i < NR; ++i) {
    a[i] = _mm256_loadu_ps(acc + static_cast<size_t>(i) * acc_stride);
    b[i] = _mm256_loadu_ps(acc + static_cast<size_t>(i) * acc_stride + 8);
  }
  for (int k = 0; k < len; ++k) {
    const __m256 v0 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * kVitAttnW);
    const __m256 v1 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * kVitAttnW + 8);
    for (int i = 0; i < NR; ++i) {
      const __m256 pv = _mm256_broadcast_ss(p + static_cast<size_t>(i) * p_stride + k);
      a[i] = _mm256_fmadd_ps(pv, v0, a[i]);
      b[i] = _mm256_fmadd_ps(pv, v1, b[i]);
    }
  }
  for (int i = 0; i < NR; ++i) {
    _mm256_storeu_ps(acc + static_cast<size_t>(i) * acc_stride, a[i]);
    _mm256_storeu_ps(acc + static_cast<size_t>(i) * acc_stride + 8, b[i]);
  }
}

// One tile: nq <= kVitAttnQB queries of one head against all packed keys and values.
inline void vit_attn_tile_avx2(int seq, int hd, int nq, const float *q, size_t q_stride, const float *kp, const float *vp, float scale,
                               float *scores, float *acc, float *out, size_t out_stride) {
  const int kpanels = (seq + kVitAttnW - 1) / kVitAttnW, vpanels = (hd + kVitAttnW - 1) / kVitAttnW;
  const size_t ss = static_cast<size_t>(kpanels) * kVitAttnW, as = static_cast<size_t>(vpanels) * kVitAttnW;
  for (int kb = 0; kb < kpanels; ++kb) {
    const float *panel = kp + static_cast<size_t>(kb) * kVitAttnW * hd;
    float *s = scores + static_cast<size_t>(kb) * kVitAttnW;
    int i = 0;
    for (; i + kVitAttnNR <= nq; i += kVitAttnNR)
      vit_attn_scores_avx2<kVitAttnNR>(hd, q + static_cast<size_t>(i) * q_stride, q_stride, panel, scale, s + static_cast<size_t>(i) * ss, ss);
    for (; i < nq; ++i) vit_attn_scores_avx2<1>(hd, q + static_cast<size_t>(i) * q_stride, q_stride, panel, scale, s + static_cast<size_t>(i) * ss, ss);
  }
  float inv[kVitAttnQB];
  for (int i = 0; i < nq; ++i) {
    float *s = scores + static_cast<size_t>(i) * ss;
    // the last panel's lanes past the sequence take no part: exp leaves them at the smallest normal float (a finite
    // value, as icpx's default fast maths does not promise infinities)
    std::fill(s + seq, s + ss, -1e30f);
    float sum = 0.0f;
    vit_attn_exp_row_avx2(s, static_cast<int>(ss), vit_attn_max_avx2(s, static_cast<int>(ss)), &sum);
    inv[i] = 1.0f / sum;
  }
  std::fill(acc, acc + static_cast<size_t>(nq) * as, 0.0f);
  for (int k0 = 0; k0 < seq; k0 += kVitAttnKB) {
    const int len = std::min(kVitAttnKB, seq - k0);
    for (int vb = 0; vb < vpanels; ++vb) {
      const float *panel = vp + (static_cast<size_t>(vb) * seq + k0) * kVitAttnW;
      float *a = acc + static_cast<size_t>(vb) * kVitAttnW;
      int i = 0;
      for (; i + kVitAttnNR <= nq; i += kVitAttnNR)
        vit_attn_values_avx2<kVitAttnNR>(len, scores + static_cast<size_t>(i) * ss + k0, ss, panel, a + static_cast<size_t>(i) * as, as);
      for (; i < nq; ++i) vit_attn_values_avx2<1>(len, scores + static_cast<size_t>(i) * ss + k0, ss, panel, a + static_cast<size_t>(i) * as, as);
    }
  }
  for (int i = 0; i < nq; ++i)
    for (int c = 0; c < hd; ++c) out[static_cast<size_t>(i) * out_stride + c] = acc[static_cast<size_t>(i) * as + c] * inv[i];
}

inline void vit_attention_cpu_avx2(int seq, int heads, int hd, const float *qkv, float scale, float *o, int nthreads) {
  if (seq <= 0 || heads <= 0 || hd <= 0) return;
  const size_t d = static_cast<size_t>(heads) * hd, stride = 3 * d;
  const int kpanels = (seq + kVitAttnW - 1) / kVitAttnW, vpanels = (hd + kVitAttnW - 1) / kVitAttnW;
  const int tiles = (seq + kVitAttnQB - 1) / kVitAttnQB;
  std::vector<float> kp(static_cast<size_t>(kpanels) * kVitAttnW * hd);      // [kpanels][hd][16 keys]
  std::vector<float> vp(static_cast<size_t>(vpanels) * seq * kVitAttnW);     // [vpanels][seq][16 channels]
  for (int h = 0; h < heads; ++h) {
    const size_t ho = static_cast<size_t>(h) * hd;
    vit_attn_parallel(kpanels, nthreads, [&](int kb) {
      const int k0 = kb * kVitAttnW, kn = std::min(kVitAttnW, seq - k0);
      float *kd = kp.data() + static_cast<size_t>(kb) * kVitAttnW * hd;
      for (int i = 0; i < kn; ++i) {
        const float *row = qkv + static_cast<size_t>(k0 + i) * stride + ho;
        const float *k = row + d, *v = row + 2 * d;
        for (int c = 0; c < hd; ++c) kd[static_cast<size_t>(c) * kVitAttnW + i] = k[c];
        for (int vb = 0; vb < vpanels; ++vb) {
          const int c0 = vb * kVitAttnW, cn = std::min(kVitAttnW, hd - c0);
          std::copy(v + c0, v + c0 + cn, vp.data() + (static_cast<size_t>(vb) * seq + k0 + i) * kVitAttnW);
        }
      }
    });
    vit_attn_parallel(tiles, nthreads, [&](int t) {
      thread_local std::vector<float> scores, acc;
      scores.resize(static_cast<size_t>(kVitAttnQB) * kpanels * kVitAttnW);
      acc.resize(static_cast<size_t>(kVitAttnQB) * vpanels * kVitAttnW);
      const int q0 = t * kVitAttnQB, nq = std::min(kVitAttnQB, seq - q0);
      vit_attn_tile_avx2(seq, hd, nq, qkv + static_cast<size_t>(q0) * stride + ho, stride, kp.data(), vp.data(), scale, scores.data(),
                         acc.data(), o + static_cast<size_t>(q0) * d + ho, d);
    });
  }
}
#endif

inline void vit_attention_cpu(int seq, int heads, int hd, const float *qkv, float scale, float *o, int nthreads) {
#if XENITHIUM_VIT_ATTN_X86_AVX2_DISPATCH
  static const bool has_avx2_fma = []() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  if (has_avx2_fma) {
    vit_attention_cpu_avx2(seq, heads, hd, qkv, scale, o, nthreads);
    return;
  }
#endif
  vit_attention_cpu_scalar(seq, heads, hd, qkv, scale, o, nthreads);
}

}  // namespace xenithium::kernels

// Prototype 4 (llm-yyi.4): Fused TP2 INT8-g32 AllReduce + NemoChonk mHC Stream Update / Next RMSNorm
// and Fused TP2 INT8-g32 MoE AllReduce (3840 cols) + Routed 768-col RMSNorm (128-GRF ESIMD, zero spill).

#include "xenithium/kernels/residual/nemo_ar_mhc.hpp"
#include "comm/mailbox_esimd.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <stdexcept>

namespace xenithium::kernels::nemo_ar_mhc {
namespace {

namespace esimd = sycl::ext::intel::esimd;

class NemoArI8WriteReadK;
template <bool NextDual>
class NemoArI8WriteNextK;
class NemoArI8WriteOnlyK;
class NemoArI8MoeRmsK;

inline void check_wire_args(const PairWire &wire, int rows) {
  if (rows < 1 || rows > kNemoArMaxRows || !wire.inbox || !wire.peer_inbox || !wire.error || !wire.i8 ||
      wire.quad.on() || wire.owner.on())
    throw std::invalid_argument("nemo_ar_mhc: requires TP2 i8 PairWire and rows in 1..32");
}

template <bool NextDual>
sycl::event launch_ar_i8_write_next(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                    float *streams, const float *mix, const float *wr,
                                    const float *next_attn_r, const float *next_attn_norm, float *next_x_f32,
                                    bf16 *next_x_bf16, const float *next_moe_r, const float *next_moe_norm,
                                    float *next_skip_f32, bf16 *next_skip_bf16, int rows) {
  constexpr int kWg = 24; // 24 x 128 = 3072 (kNemoDim)
  uint32_t *const inbox = wire.inbox;
  uint32_t *const peer = wire.peer_inbox;
  uint32_t *const err = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  const size_t par_row_base = static_cast<size_t>(parity & 1) * static_cast<size_t>(kPairRows);

  return q.parallel_for<NemoArI8WriteNextK<NextDual>>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<256>();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        const int j0 = tid * 128;
        const size_t off = static_cast<size_t>(row) * kNemoDim + static_cast<size_t>(j0);
        const size_t at = (par_row_base + static_cast<size_t>(row)) * static_cast<size_t>(kNemoMoeArN) +
                          static_cast<size_t>(j0);

        // Stage 1: In-register TP2 INT8-g32 AllReduce (bit-identical to pair_reduce i8 + bf16 rounding point)
        esimd::simd<float, 128> p;
        p.template select<64, 1>(0) = esimd::block_load<float, 64>(part + off);
        p.template select<64, 1>(64) = esimd::block_load<float, 64>(part + off + 64);
        p = mail::exchange_i8<128>(p, peer + at, inbox + at, kPairMailEmpty, wait_cycles, err, spin_backoff);
        esimd::simd<bf16, 128> yb = p;

        // Stage 2: mHC 3-stream update + dual/single next-block RMSNorm (zero ar_out DRAM round-trip)
        const size_t sbase = static_cast<size_t>(row) * 3u * kNemoDim + static_cast<size_t>(j0);
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
        const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
        const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
        const float a0 = next_attn_r[0], a1 = next_attn_r[1], a2 = next_attn_r[2];
        const float r0 = NextDual ? next_moe_r[0] : 0.f;
        const float r1 = NextDual ? next_moe_r[1] : 0.f;
        const float r2 = NextDual ? next_moe_r[2] : 0.f;

        const esimd::simd<float, 64> s00 = esimd::block_load<float, 64>(streams + sbase);
        const esimd::simd<float, 64> s01 = esimd::block_load<float, 64>(streams + sbase + 64);
        const esimd::simd<float, 64> s10 = esimd::block_load<float, 64>(streams + sbase + kNemoDim);
        const esimd::simd<float, 64> s11 = esimd::block_load<float, 64>(streams + sbase + kNemoDim + 64);
        const esimd::simd<float, 64> s20 = esimd::block_load<float, 64>(streams + sbase + 2 * kNemoDim);
        const esimd::simd<float, 64> s21 = esimd::block_load<float, 64>(streams + sbase + 2 * kNemoDim + 64);
        const esimd::simd<float, 64> y0(yb.template select<64, 1>(0).read());
        const esimd::simd<float, 64> y1(yb.template select<64, 1>(64).read());

        const esimd::simd<float, 64> u00 = m0 * s00 + m1 * s10 + m2 * s20 + w0 * y0;
        const esimd::simd<float, 64> u01 = m0 * s01 + m1 * s11 + m2 * s21 + w0 * y1;
        const esimd::simd<float, 64> u10 = m3 * s00 + m4 * s10 + m5 * s20 + w1 * y0;
        const esimd::simd<float, 64> u11 = m3 * s01 + m4 * s11 + m5 * s21 + w1 * y1;
        const esimd::simd<float, 64> u20 = m6 * s00 + m7 * s10 + m8 * s20 + w2 * y0;
        const esimd::simd<float, 64> u21 = m6 * s01 + m7 * s11 + m8 * s21 + w2 * y1;

        esimd::block_store<float, 64>(streams + sbase, u00);
        esimd::block_store<float, 64>(streams + sbase + 64, u01);
        esimd::block_store<float, 64>(streams + sbase + kNemoDim, u10);
        esimd::block_store<float, 64>(streams + sbase + kNemoDim + 64, u11);
        esimd::block_store<float, 64>(streams + sbase + 2 * kNemoDim, u20);
        esimd::block_store<float, 64>(streams + sbase + 2 * kNemoDim + 64, u21);

        const esimd::simd<float, 64> va0 = u00 * a0 + u10 * a1 + u20 * a2;
        const esimd::simd<float, 64> va1 = u01 * a0 + u11 * a1 + u21 * a2;
        const float ssa = esimd::reduce<float>(va0 * va0 + va1 * va1, std::plus<>{});
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                     esimd::simd<float, 1>(ssa));
        if (tid < 8)
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((kWg + tid) * 4)),
                                       esimd::simd<float, 1>(0.f));

        esimd::simd<float, 64> vm0, vm1;
        if constexpr (NextDual) {
          vm0 = u00 * r0 + u10 * r1 + u20 * r2;
          vm1 = u01 * r0 + u11 * r1 + u21 * r2;
          const float ssm = esimd::reduce<float>(vm0 * vm0 + vm1 * vm1, std::plus<>{});
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(128u + static_cast<uint32_t>(tid * 4)),
                                       esimd::simd<float, 1>(ssm));
          if (tid < 8)
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(128u + static_cast<uint32_t>((kWg + tid) * 4)),
                                         esimd::simd<float, 1>(0.f));
        }
        esimd::barrier();

        const float inv_a = esimd::rsqrt(esimd::simd<float, 1>(
            esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{}) / float(kNemoDim) + kNemoEps))[0];
        const esimd::simd<float, 64> na0 = esimd::block_load<float, 64>(next_attn_norm + j0);
        const esimd::simd<float, 64> na1 = esimd::block_load<float, 64>(next_attn_norm + j0 + 64);
        const esimd::simd<float, 64> ya0 = va0 * inv_a * na0;
        const esimd::simd<float, 64> ya1 = va1 * inv_a * na1;
        if (next_x_f32) {
          esimd::block_store<float, 64>(next_x_f32 + off, ya0);
          esimd::block_store<float, 64>(next_x_f32 + off + 64, ya1);
        }
        esimd::simd<bf16, 128> xa_b;
        xa_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(ya0);
        xa_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(ya1);
        esimd::block_store<bf16, 128>(next_x_bf16 + off, xa_b);

        if constexpr (NextDual) {
          const float inv_m = esimd::rsqrt(esimd::simd<float, 1>(
              esimd::reduce<float>(esimd::slm_block_load<float, 32>(128), std::plus<>{}) / float(kNemoDim) +
              kNemoEps))[0];
          const esimd::simd<float, 64> nm0 = esimd::block_load<float, 64>(next_moe_norm + j0);
          const esimd::simd<float, 64> nm1 = esimd::block_load<float, 64>(next_moe_norm + j0 + 64);
          const esimd::simd<float, 64> ym0 = vm0 * inv_m * nm0;
          const esimd::simd<float, 64> ym1 = vm1 * inv_m * nm1;
          if (next_skip_f32) {
            esimd::block_store<float, 64>(next_skip_f32 + off, ym0);
            esimd::block_store<float, 64>(next_skip_f32 + off + 64, ym1);
          }
          esimd::simd<bf16, 128> xm_b;
          xm_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(ym0);
          xm_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(ym1);
          esimd::block_store<bf16, 128>(next_skip_bf16 + off, xm_b);
        }
      });
}

}  // namespace

sycl::event ar_i8_write_streams_and_read_bf16(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                              float *streams, const float *mix, const float *wr,
                                              const float *next_read, const float *next_norm, bf16 *next_bf16,
                                              int rows) {
  check_wire_args(wire, rows);
  constexpr int kWg = 24; // 24 x 128 = 3072
  uint32_t *const inbox = wire.inbox;
  uint32_t *const peer = wire.peer_inbox;
  uint32_t *const err = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  const size_t par_row_base = static_cast<size_t>(parity & 1) * static_cast<size_t>(kPairRows);

  return q.parallel_for<NemoArI8WriteReadK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<128>();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        const int j0 = tid * 128;
        const size_t off = static_cast<size_t>(row) * kNemoDim + static_cast<size_t>(j0);
        const size_t at = (par_row_base + static_cast<size_t>(row)) * static_cast<size_t>(kNemoMoeArN) +
                          static_cast<size_t>(j0);

        // Stage 1: In-register TP2 INT8-g32 AllReduce + bf16 rounding point
        esimd::simd<float, 128> p;
        p.template select<64, 1>(0) = esimd::block_load<float, 64>(part + off);
        p.template select<64, 1>(64) = esimd::block_load<float, 64>(part + off + 64);
        p = mail::exchange_i8<128>(p, peer + at, inbox + at, kPairMailEmpty, wait_cycles, err, spin_backoff);
        esimd::simd<bf16, 128> yb = p;

        // Stage 2: mHC 3-stream update + next FFN RMSNorm -> next_bf16
        const size_t sbase = static_cast<size_t>(row) * 3u * kNemoDim + static_cast<size_t>(j0);
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
        const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
        const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float w0 = wr[0], w1 = wr[1], w2 = wr[2];
        const float r0 = next_read[0], r1 = next_read[1], r2 = next_read[2];

        const esimd::simd<float, 64> a0 = esimd::block_load<float, 64>(streams + sbase);
        const esimd::simd<float, 64> a1 = esimd::block_load<float, 64>(streams + sbase + 64);
        const esimd::simd<float, 64> b0 = esimd::block_load<float, 64>(streams + sbase + kNemoDim);
        const esimd::simd<float, 64> b1 = esimd::block_load<float, 64>(streams + sbase + kNemoDim + 64);
        const esimd::simd<float, 64> c0 = esimd::block_load<float, 64>(streams + sbase + 2 * kNemoDim);
        const esimd::simd<float, 64> c1 = esimd::block_load<float, 64>(streams + sbase + 2 * kNemoDim + 64);
        const esimd::simd<float, 64> y0(yb.template select<64, 1>(0).read());
        const esimd::simd<float, 64> y1(yb.template select<64, 1>(64).read());

        const esimd::simd<float, 64> u00 = m0 * a0 + m1 * b0 + m2 * c0 + w0 * y0;
        const esimd::simd<float, 64> u01 = m0 * a1 + m1 * b1 + m2 * c1 + w0 * y1;
        const esimd::simd<float, 64> u10 = m3 * a0 + m4 * b0 + m5 * c0 + w1 * y0;
        const esimd::simd<float, 64> u11 = m3 * a1 + m4 * b1 + m5 * c1 + w1 * y1;
        const esimd::simd<float, 64> u20 = m6 * a0 + m7 * b0 + m8 * c0 + w2 * y0;
        const esimd::simd<float, 64> u21 = m6 * a1 + m7 * b1 + m8 * c1 + w2 * y1;

        esimd::block_store<float, 64>(streams + sbase, u00);
        esimd::block_store<float, 64>(streams + sbase + 64, u01);
        esimd::block_store<float, 64>(streams + sbase + kNemoDim, u10);
        esimd::block_store<float, 64>(streams + sbase + kNemoDim + 64, u11);
        esimd::block_store<float, 64>(streams + sbase + 2 * kNemoDim, u20);
        esimd::block_store<float, 64>(streams + sbase + 2 * kNemoDim + 64, u21);

        const esimd::simd<float, 64> nv0 = u00 * r0 + u10 * r1 + u20 * r2;
        const esimd::simd<float, 64> nv1 = u01 * r0 + u11 * r1 + u21 * r2;
        const float ss = esimd::reduce<float>(nv0 * nv0 + nv1 * nv1, std::plus<>{});
        esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(tid * 4)),
                                     esimd::simd<float, 1>(ss));
        if (tid < 8)
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((kWg + tid) * 4)),
                                       esimd::simd<float, 1>(0.f));
        esimd::barrier();
        const float total_ss = esimd::reduce<float>(esimd::slm_block_load<float, 32>(0), std::plus<>{});
        const float inv = esimd::rsqrt(esimd::simd<float, 1>(total_ss / float(kNemoDim) + kNemoEps))[0];

        const esimd::simd<float, 64> nw0 = esimd::block_load<float, 64>(next_norm + j0);
        const esimd::simd<float, 64> nw1 = esimd::block_load<float, 64>(next_norm + j0 + 64);
        esimd::simd<bf16, 128> out_b;
        out_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(nv0 * inv * nw0);
        out_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(nv1 * inv * nw1);
        esimd::block_store<bf16, 128>(next_bf16 + off, out_b);
      });
}

sycl::event ar_i8_write_streams_and_next(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                         float *streams, const float *mix, const float *wr,
                                         const float *next_attn_r, const float *next_attn_norm, float *next_x_f32,
                                         bf16 *next_x_bf16, const float *next_moe_r, const float *next_moe_norm,
                                         float *next_skip_f32, bf16 *next_skip_bf16, int rows, bool next_dual) {
  check_wire_args(wire, rows);
  if (next_dual)
    return launch_ar_i8_write_next<true>(q, part, wire, parity, streams, mix, wr, next_attn_r, next_attn_norm,
                                         next_x_f32, next_x_bf16, next_moe_r, next_moe_norm, next_skip_f32,
                                         next_skip_bf16, rows);
  return launch_ar_i8_write_next<false>(q, part, wire, parity, streams, mix, wr, next_attn_r, next_attn_norm,
                                        next_x_f32, next_x_bf16, nullptr, nullptr, nullptr, nullptr, rows);
}

sycl::event ar_i8_write_streams_only(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                     float *streams, const float *mix, const float *wr, int rows) {
  check_wire_args(wire, rows);
  constexpr int kWg = 24;
  uint32_t *const inbox = wire.inbox;
  uint32_t *const peer = wire.peer_inbox;
  uint32_t *const err = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  const size_t par_row_base = static_cast<size_t>(parity & 1) * static_cast<size_t>(kPairRows);

  return q.parallel_for<NemoArI8WriteOnlyK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        const int j0 = tid * 128;
        const size_t off = static_cast<size_t>(row) * kNemoDim + static_cast<size_t>(j0);
        const size_t at = (par_row_base + static_cast<size_t>(row)) * static_cast<size_t>(kNemoMoeArN) +
                          static_cast<size_t>(j0);

        esimd::simd<float, 128> p;
        p.template select<64, 1>(0) = esimd::block_load<float, 64>(part + off);
        p.template select<64, 1>(64) = esimd::block_load<float, 64>(part + off + 64);
        p = mail::exchange_i8<128>(p, peer + at, inbox + at, kPairMailEmpty, wait_cycles, err, spin_backoff);
        esimd::simd<bf16, 128> yb = p;

        const size_t sbase = static_cast<size_t>(row) * 3u * kNemoDim + static_cast<size_t>(j0);
        const float m0 = mix[0], m1 = mix[1], m2 = mix[2];
        const float m3 = mix[3], m4 = mix[4], m5 = mix[5];
        const float m6 = mix[6], m7 = mix[7], m8 = mix[8];
        const float w0 = wr[0], w1 = wr[1], w2 = wr[2];

        const esimd::simd<float, 64> a0 = esimd::block_load<float, 64>(streams + sbase);
        const esimd::simd<float, 64> a1 = esimd::block_load<float, 64>(streams + sbase + 64);
        const esimd::simd<float, 64> b0 = esimd::block_load<float, 64>(streams + sbase + kNemoDim);
        const esimd::simd<float, 64> b1 = esimd::block_load<float, 64>(streams + sbase + kNemoDim + 64);
        const esimd::simd<float, 64> c0 = esimd::block_load<float, 64>(streams + sbase + 2 * kNemoDim);
        const esimd::simd<float, 64> c1 = esimd::block_load<float, 64>(streams + sbase + 2 * kNemoDim + 64);
        const esimd::simd<float, 64> y0(yb.template select<64, 1>(0).read());
        const esimd::simd<float, 64> y1(yb.template select<64, 1>(64).read());

        esimd::block_store<float, 64>(streams + sbase, m0 * a0 + m1 * b0 + m2 * c0 + w0 * y0);
        esimd::block_store<float, 64>(streams + sbase + 64, m0 * a1 + m1 * b1 + m2 * c1 + w0 * y1);
        esimd::block_store<float, 64>(streams + sbase + kNemoDim, m3 * a0 + m4 * b0 + m5 * c0 + w1 * y0);
        esimd::block_store<float, 64>(streams + sbase + kNemoDim + 64, m3 * a1 + m4 * b1 + m5 * c1 + w1 * y1);
        esimd::block_store<float, 64>(streams + sbase + 2 * kNemoDim, m6 * a0 + m7 * b0 + m8 * c0 + w2 * y0);
        esimd::block_store<float, 64>(streams + sbase + 2 * kNemoDim + 64, m6 * a1 + m7 * b1 + m8 * c1 + w2 * y1);
      });
}

sycl::event ar_i8_moe_and_rms_bf16(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                   const float *routed_norm, bf16 *ar_out, bf16 *red_bf16, int rows) {
  check_wire_args(wire, rows);
  constexpr int kWg = 30; // 30 x 128 = 3840 (kNemoMoeArN)
  uint32_t *const inbox = wire.inbox;
  uint32_t *const peer = wire.peer_inbox;
  uint32_t *const err = wire.error;
  const uint64_t wait_cycles = wire.wait_cycles;
  const uint32_t spin_backoff = wire.spin_backoff;
  const size_t par_row_base = static_cast<size_t>(parity & 1) * static_cast<size_t>(kPairRows);

  return q.parallel_for<NemoArI8MoeRmsK>(
      sycl::nd_range<1>(static_cast<size_t>(rows) * kWg, kWg), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        esimd::slm_init<64>(); // 16 floats (6 active latent threads + 2 zero-padded)
        const int tid = static_cast<int>(it.get_local_id(0));
        const int row = static_cast<int>(it.get_group(0));
        const int j0 = tid * 128;
        const size_t off = static_cast<size_t>(row) * kNemoMoeArN + static_cast<size_t>(j0);
        const size_t at = (par_row_base + static_cast<size_t>(row)) * static_cast<size_t>(kNemoMoeArN) +
                          static_cast<size_t>(j0);

        esimd::simd<float, 128> p;
        p.template select<64, 1>(0) = esimd::block_load<float, 64>(part + off);
        p.template select<64, 1>(64) = esimd::block_load<float, 64>(part + off + 64);
        p = mail::exchange_i8<128>(p, peer + at, inbox + at, kPairMailEmpty, wait_cycles, err, spin_backoff);
        esimd::simd<bf16, 128> yb = p;

        esimd::simd<float, 64> vf0, vf1;
        if (tid < 24) {
          esimd::block_store<bf16, 128>(ar_out + off, yb);
        } else {
          const int sub = tid - 24; // 0..5 (6 x 128 = 768 = kNemoLatent)
          vf0 = esimd::simd<float, 64>(yb.template select<64, 1>(0).read());
          vf1 = esimd::simd<float, 64>(yb.template select<64, 1>(64).read());
          const float ss = esimd::reduce<float>(vf0 * vf0 + vf1 * vf1, std::plus<>{});
          esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>(sub * 4)),
                                       esimd::simd<float, 1>(ss));
          if (sub < 2)
            esimd::slm_scatter<float, 1>(esimd::simd<uint32_t, 1>(static_cast<uint32_t>((6 + sub) * 4)),
                                         esimd::simd<float, 1>(0.f));
        }
        esimd::barrier();

        if (tid >= 24) {
          const int sub = tid - 24;
          const float total_ss = esimd::reduce<float>(esimd::slm_block_load<float, 8>(0), std::plus<>{});
          const float inv = esimd::rsqrt(esimd::simd<float, 1>(total_ss / float(kNemoLatent) + kNemoEps))[0];
          const int rj = sub * 128;
          const esimd::simd<float, 64> nw0 = esimd::block_load<float, 64>(routed_norm + rj);
          const esimd::simd<float, 64> nw1 = esimd::block_load<float, 64>(routed_norm + rj + 64);
          esimd::simd<bf16, 128> out_b;
          out_b.template select<64, 1>(0) = esimd::simd<bf16, 64>(vf0 * inv * nw0);
          out_b.template select<64, 1>(64) = esimd::simd<bf16, 64>(vf1 * inv * nw1);
          esimd::block_store<bf16, 128>(red_bf16 + static_cast<size_t>(row) * kNemoLatent + rj, out_b);
        }
      });
}

}  // namespace xenithium::kernels::nemo_ar_mhc

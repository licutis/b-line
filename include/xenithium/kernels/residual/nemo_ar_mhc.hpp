#pragma once
// Prototype 4 (llm-yyi.4): Fused TP2 INT8-g32 AllReduce + NemoChonk mHC Stream Update / Next RMSNorm
// and Fused TP2 INT8-g32 MoE AllReduce (3840 cols) + Routed 768-col RMSNorm (128-GRF ESIMD, zero spill).

#include "xenithium/kernels/comm/wire.hpp"
#include "xenithium/kernels/comm/wire_policy.hpp"

#include <sycl/sycl.hpp>

namespace xenithium::kernels::nemo_ar_mhc {

using bf16 = sycl::ext::oneapi::bfloat16;

// Fused TP2 i8 AR (3072 cols) + mHC write_streams + read_streams + RMSNorm -> next_bf16 (post-attn blocks with FFN).
sycl::event ar_i8_write_streams_and_read_bf16(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                              float *streams, const float *mix, const float *wr,
                                              const float *next_read, const float *next_norm, bf16 *next_bf16,
                                              int rows);

// Fused TP2 i8 AR (3072 cols) + mHC write_streams + NEXT block's dual/single read_streams + RMSNorm
// (attention-only blocks, 4 dense FFN blocks, and block 39 fused head).
sycl::event ar_i8_write_streams_and_next(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                         float *streams, const float *mix, const float *wr,
                                         const float *next_attn_r, const float *next_attn_norm, float *next_x_f32,
                                         bf16 *next_x_bf16, const float *next_moe_r, const float *next_moe_norm,
                                         float *next_skip_f32, bf16 *next_skip_bf16, int rows, bool next_dual);

// Fused TP2 i8 AR (3072 cols) + mHC write_streams only (rare non-fused boundary, e.g. layer 0 w/ engram_graft).
sycl::event ar_i8_write_streams_only(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                     float *streams, const float *mix, const float *wr, int rows);

// Fused TP2 i8 AR (3840 cols = 30 x 128) for MoE FFN:
//   - cols [0..3072) -> stored as bf16 into ar_out[row * 3840 + 0..3072) (shared expert sum)
//   - cols [3072..3840) -> fused 768-col RMSNorm -> stored as bf16 into red_bf16[row * 768 + 0..768) (routed latent)
sycl::event ar_i8_moe_and_rms_bf16(sycl::queue &q, const float *part, const PairWire &wire, int parity,
                                   const float *routed_norm, bf16 *ar_out, bf16 *red_bf16, int rows);

}  // namespace xenithium::kernels::nemo_ar_mhc

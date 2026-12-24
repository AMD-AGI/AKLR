/**
 * \brief DeepSeek-V4 C4 compression for a verify step: SGLang v0.5.23's c4_v2.cuh cut to its prefill (verify)
 * plan, the kv_score read as bf16 into the fp32 math (SrcFloat), and compress + state write + store in one launch.
 * Device code (c4_forward, the roles, the epilogues) is shared with c4_post_gemm.cuh.
 *
 * Buffers:
 *
 * kv_buffer: [num_indices, 8, head_dim * 4]
 * - last dimension layout: | kv overlap | kv | score overlap | score |
 * kv_input: [batch_size, head_dim * 4]
 * kv_output: [batch_size, head_dim]
 * score_bias (ape): [8, head_dim]
 * plan_c/plan_w: [variable length]
 *
 * For prefill, batch_size = num_q_tokens
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/tile.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/compress_v2.cuh>
#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>
#include <sgl_kernel/math.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/object.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace sglang {
inline namespace aklr_v4pro {

using PlanC = device::compress::CompressPlan;
using PlanW = device::compress::WritePlan;

/// \brief Each thread will handle this many elements (split along head_dim)
constexpr int32_t kTileElements = 4;

/// \brief Need to improve register usage to reduce latency
#define C4_KERNEL __global__ __launch_bounds__(128, 4)

struct Compress4PrefillParams {
  void* __restrict__ kv_buffer;
  const void* __restrict__ kv_input;
  void* __restrict__ kv_output;
  const void* __restrict__ score_bias;
  const PlanC* __restrict__ plan_c;
  const PlanW* __restrict__ plan_w;
  uint32_t num_compress;
  uint32_t num_write;
};

template <int64_t kHeadDim_>
struct C4Trait {
  static constexpr int64_t kTileDim = kTileElements * device::kWarpThreads;  // 128
  static constexpr int64_t kHeadDim = kHeadDim_;
  static constexpr int64_t kOverlapOffset = kHeadDim;
  static constexpr int64_t kScoreOffset = kHeadDim * 2;
  static constexpr int64_t kElementSize = kHeadDim * 4;
  static constexpr int64_t kPageElementSize = 4 * kElementSize;  // page size = 4
  static constexpr uint32_t kNumSplit = kHeadDim / kTileDim;
  static_assert(kHeadDim % kTileDim == 0);
};

template <typename Trait, bool kUsePDL, typename BufferFloat, typename InputFloat, typename OutFloat,
          typename SrcFloat = InputFloat>
SGL_DEVICE void c4_forward(
    const BufferFloat* kv_buf_0,  // overlap [4n - 4, 4n - 1]
    const BufferFloat* kv_buf_1,  // normal [4n + 0, 4n + 3]
    const SrcFloat* kv_src,       // ragged pointer at position = 4n + 3
    OutFloat* kv_out,
    const InputFloat* score_bias,
    const bool should_overlap,
    const int32_t buffer_len) {
  using namespace device;

  using StorageIn = AlignedVector<InputFloat, kTileElements>;
  const auto gmem_in = tile::Memory<StorageIn>::warp();
  StorageIn kv[8];
  StorageIn score[8];
  StorageIn bias[8];

  // kv_src read as SrcFloat, held as InputFloat (exact when SrcFloat is the narrower type)
  using StorageSrc = AlignedVector<SrcFloat, kTileElements>;
  const auto gmem_src = tile::Memory<StorageSrc>::warp();
  const auto load_src = [&](const SrcFloat* p) -> StorageIn {
    if constexpr (std::is_same_v<SrcFloat, InputFloat>) {
      return gmem_in.load(p);
    } else {
      const auto t = gmem_src.load(p);
      StorageIn r;
#pragma unroll
      for (int32_t j = 0; j < kTileElements; ++j) r[j] = cast<InputFloat>(t[j]);
      return r;
    }
  };

#pragma unroll
  for (int32_t i = 0; i < 8; ++i) {
    bias[i] = gmem_in.load(score_bias + i * Trait::kHeadDim);
  }

  if constexpr (std::is_same_v<BufferFloat, InputFloat> && std::is_same_v<SrcFloat, InputFloat>) {
    if (should_overlap) {
      const auto kv_start = kv_src - 7 * Trait::kElementSize;  // point to start
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        const auto src = i < buffer_len ? kv_buf_0 : kv_start;
        const auto base = src + i * Trait::kElementSize;
        kv[i] = gmem_in.load(base);
        score[i] = gmem_in.load(base + Trait::kScoreOffset);
      }
    } else {
      [[unlikely]];
      constexpr float kFloatNegInf = -FLT_MAX;
#pragma unroll
      for (int32_t i = 0; i < 4; ++i) {
        kv[i].fill(cast<InputFloat>(0.0f));
        score[i].fill(cast<InputFloat>(kFloatNegInf));
      }
    }

    const auto kv_start = kv_src - 3 * Trait::kElementSize;  // point to start
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      const auto src = i + 4 < buffer_len ? kv_buf_1 : kv_start;
      const auto base = src + i * Trait::kElementSize + Trait::kOverlapOffset;
      kv[i + 4] = gmem_in.load(base);
      score[i + 4] = gmem_in.load(base + Trait::kScoreOffset);
    }
  } else if constexpr (!std::is_same_v<SrcFloat, InputFloat>) {  // narrower kv_src: one load a row, no branch
    static_assert(sizeof(BufferFloat) == 4 && sizeof(SrcFloat) == 2 && std::is_same_v<InputFloat, float>);
    using Raw = AlignedVector<uint32_t, kTileElements>;  // 4 fp32, or 8 bf16 (this lane's 4 and a neighbour's)
    const uint32_t lane = get_lane_id();
    const uint32_t half = lane & 1;
    const auto at_buf = [&](const BufferFloat* p) { return reinterpret_cast<const Raw*>(p) + lane; };
    const auto at_src = [&](const SrcFloat* p) { return reinterpret_cast<const Raw*>(p) + (lane >> 1); };
    constexpr float kFloatNegInf = -FLT_MAX;
#pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
      // rows 0-3: the overlap window (only when should_overlap), rows 4-7: the normal window
      const bool live = i < 4 ? should_overlap : true;
      const bool from_buf = live && i < buffer_len;
      const bool from_src = live && i >= buffer_len;
      const auto buf_row = i < 4 ? kv_buf_0 + i * Trait::kElementSize
                                 : kv_buf_1 + (i - 4) * Trait::kElementSize + Trait::kOverlapOffset;
      const auto src_row = !from_src ? kv_src
                           : i < 4   ? kv_src + (i - 7) * Trait::kElementSize
                                     : kv_src + (i - 7) * Trait::kElementSize + Trait::kOverlapOffset;
      const Raw rk = *(from_buf ? at_buf(buf_row) : at_src(src_row));
      const Raw rs = *(from_buf ? at_buf(buf_row + Trait::kScoreOffset) : at_src(src_row + Trait::kScoreOffset));
#pragma unroll
      for (int32_t j = 0; j < kTileElements; ++j) {
        const uint32_t wk = half ? rk[2 + j / 2] : rk[j / 2];
        const uint32_t ws = half ? rs[2 + j / 2] : rs[j / 2];
        const float sk = __uint_as_float(j % 2 ? (wk & 0xffff0000u) : (wk << 16));
        const float ss = __uint_as_float(j % 2 ? (ws & 0xffff0000u) : (ws << 16));
        kv[i][j] = from_buf ? __uint_as_float(rk[j]) : from_src ? sk : 0.0f;
        score[i][j] = from_buf ? __uint_as_float(rs[j]) : from_src ? ss : kFloatNegInf;
      }
    }
  } else {  // mixed dtype
    using StorageBuffer = AlignedVector<BufferFloat, kTileElements>;
    const auto gmem_buffer = tile::Memory<StorageBuffer>::warp();
    const auto kv_start_0 = kv_src - 7 * Trait::kElementSize;  // point to start

#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      if (should_overlap && i < buffer_len) {
        const auto base = kv_buf_0 + i * Trait::kElementSize;
        const auto kv_tmp = gmem_buffer.load(base);
        const auto score_tmp = gmem_buffer.load(base + Trait::kScoreOffset);
#pragma unroll
        for (int32_t j = 0; j < kTileElements; ++j) {
          kv[i][j] = cast<InputFloat>(kv_tmp[j]);
          score[i][j] = cast<InputFloat>(score_tmp[j]);
        }
      } else if (should_overlap) {
        const auto base = kv_start_0 + i * Trait::kElementSize;
        kv[i] = load_src(base);
        score[i] = load_src(base + Trait::kScoreOffset);
      } else {
        [[unlikely]];
        constexpr float kFloatNegInf = -FLT_MAX;
        kv[i].fill(cast<InputFloat>(0.0f));
        score[i].fill(cast<InputFloat>(kFloatNegInf));
      }
    }

    const auto kv_start = kv_src - 3 * Trait::kElementSize;  // point to start
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      if (i + 4 < buffer_len) {
        const auto base = kv_buf_1 + i * Trait::kElementSize + Trait::kOverlapOffset;
        const auto kv_tmp = gmem_buffer.load(base);
        const auto score_tmp = gmem_buffer.load(base + Trait::kScoreOffset);
#pragma unroll
        for (int32_t j = 0; j < kTileElements; ++j) {
          kv[i + 4][j] = cast<InputFloat>(kv_tmp[j]);
          score[i + 4][j] = cast<InputFloat>(score_tmp[j]);
        }
      } else {
        const auto base = kv_start + i * Trait::kElementSize + Trait::kOverlapOffset;
        kv[i + 4] = load_src(base);
        score[i + 4] = load_src(base + Trait::kScoreOffset);
      }
    }
  }

  /// NOTE: part 2: safe online softmax + weighted sum
  using StorageOut = AlignedVector<OutFloat, kTileElements>;
  const auto gmem_out = tile::Memory<StorageOut>::warp();
  StorageOut result;

  // consume 32 fp registers
  float score_fp32[kTileElements][8];

  // convert to fp32 and apply bias first
#pragma unroll
  for (int32_t i = 0; i < kTileElements; ++i) {
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      score_fp32[i][j] = cast<float>(score[j][i]) + cast<float>(bias[j][i]);
    }
  }

#pragma unroll
  for (int32_t i = 0; i < kTileElements; ++i) {
    const auto& score = score_fp32[i];
    float max_value = score[0];
    float sum_exp_value = 0.0f;

#pragma unroll
    for (int32_t j = 1; j < 8; ++j) {
      const auto fp32_score = score[j];
      max_value = fmaxf(max_value, fp32_score);
    }

    float sum_product = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < 8; ++j) {
      const auto fp32_score = score[j];
      const auto exp_score = __expf(fp32_score - max_value);
      sum_product += cast<float>(kv[j][i]) * exp_score;
      sum_exp_value += exp_score;
    }

    result[i] = cast<OutFloat>(sum_product / sum_exp_value);
  }

  // overlap the store with the next iteration's load
  PDLTriggerSecondary<kUsePDL>();
  gmem_out.store(kv_out, result);
}

template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
SGL_DEVICE void flash_c4_prefill_role(const Compress4PrefillParams& params, const uint32_t block_id) {
  using namespace device;
  using Trait = C4Trait<kHeadDim>;

  const uint32_t global_tid = block_id * blockDim.x + threadIdx.x;
  const uint32_t global_wid = global_tid / kWarpThreads;      // warp id
  const uint32_t global_pid = global_wid / Trait::kNumSplit;  // plan id
  const uint32_t global_sid = global_wid % Trait::kNumSplit;  // split id
  const int64_t split_offset = global_sid * Trait::kTileDim;
  if (global_pid >= params.num_compress) return;

  const auto plan = params.plan_c[global_pid];
  const auto kv_input = static_cast<const SrcFloat*>(params.kv_input) + split_offset;
  const auto kv_output = static_cast<OutFloat*>(params.kv_output) + split_offset;
  const auto kv_buffer = static_cast<BufferFloat*>(params.kv_buffer) + split_offset;
  const auto score_bias = static_cast<const InputFloat*>(params.score_bias) + split_offset;
  if (plan.is_invalid()) return;

  const auto kv_src = kv_input + plan.ragged_id * Trait::kElementSize;
  // Compact output: one row per compress plan, indexed by `global_pid`.
  const auto kv_out = kv_output + global_pid * Trait::kHeadDim;
  const auto kv_buf_0 = kv_buffer + plan.read_page_0 * Trait::kPageElementSize;
  const auto kv_buf_1 = kv_buffer + plan.read_page_1 * Trait::kPageElementSize;
  const bool need_overlap = plan.seq_len > 4;
  PDLWaitPrimary<kUsePDL>();
  c4_forward<Trait, kUsePDL, BufferFloat, InputFloat, OutFloat, SrcFloat>(
      kv_buf_0, kv_buf_1, kv_src, kv_out, score_bias, need_overlap, plan.buffer_len);
}

template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
SGL_DEVICE void write_c4_prefill_role(const Compress4PrefillParams& params, const uint32_t block_id) {
  using namespace device;
  using Trait = C4Trait<kHeadDim>;
  using StorageInput = AlignedVector<SrcFloat, kTileElements>;

  const uint32_t global_tid = block_id * blockDim.x + threadIdx.x;
  const uint32_t global_wid = global_tid / kWarpThreads;      // warp id
  const uint32_t global_pid = global_wid / Trait::kNumSplit;  // plan id
  const uint32_t global_sid = global_wid % Trait::kNumSplit;  // split id
  // split the contiguous `kHeadDim * 4` into `kNumSplit` tiles
  // each warp handles 1 contiguous tile (in contrast, decode handle the strided head_dim)
  const int64_t split_offset = global_sid * (Trait::kTileDim * 4);
  if (global_pid >= params.num_write) return;

  const auto plan = params.plan_w[global_pid];
  const auto kv_input = static_cast<const SrcFloat*>(params.kv_input) + split_offset;
  const auto kv_buffer = static_cast<BufferFloat*>(params.kv_buffer) + split_offset;
  if (plan.is_invalid()) return;

  // each warp will handle a contiguous region
  const auto kv_src = kv_input + plan.ragged_id * Trait::kElementSize;
  const auto kv_buf = kv_buffer + plan.write_loc * Trait::kElementSize;
  const auto gmem_input = tile::Memory<StorageInput>::warp();

  PDLWaitPrimary<kUsePDL>();
  StorageInput data[4];
#pragma unroll
  for (int32_t i = 0; i < 4; ++i) {
    data[i] = gmem_input.load(kv_src, i);
  }

  if constexpr (std::is_same_v<BufferFloat, SrcFloat>) {
    PDLTriggerSecondary<kUsePDL>();
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      gmem_input.store(kv_buf, data[i], i);
    }
  } else {
    using StorageBuffer = AlignedVector<BufferFloat, kTileElements>;
    const auto gmem_buffer = tile::Memory<StorageBuffer>::warp();

    StorageBuffer data_cast[4];
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
#pragma unroll
      for (int32_t j = 0; j < kTileElements; ++j) {
        data_cast[i][j] = cast<BufferFloat>(data[i][j]);
      }
    }
    PDLTriggerSecondary<kUsePDL>();
#pragma unroll
    for (int32_t i = 0; i < 4; ++i) {
      gmem_buffer.store(kv_buf, data_cast[i], i);
    }
  }
}

/// \brief Fused_norm_rope_flashmla's operands (fp8 two-pool, page size 1).
struct C4StoreParams {
  const float* __restrict__ weight;     // [512] fp32 norm weight
  const float* __restrict__ freqs_cis;  // [max_pos, 64] fp32, real/imag interleaved
  const int64_t* __restrict__ out_loc;  // [num_q_tokens], by the plan's ragged id
  uint8_t* __restrict__ kvcache;        // [slots, 512] B: 448 fp8 nope + 7 UE8M0 scales (twice)
  uint8_t* __restrict__ kvcache_rope;   // [slots, 128] B: 64 bf16 rope
  float eps;
  uint32_t compress_ratio;
};

/// The norm + rope + fp8 two-pool store of compress plan `pid`'s 512-float row (this block's), as
/// fused_norm_rope_flashmla<float, CompressExtend, 0, false, V4, *, true> computes it: 128 threads each play
/// virtual threads t and t + 128 of that kernel's 256.
SGL_DEVICE void c4_store_epilogue(const Compress4PrefillParams& params, const C4StoreParams& s, const uint32_t pid) {
  using namespace device;
  constexpr int64_t kHeadDim = 512;
  constexpr int64_t kRopeDim = 64;
  constexpr uint32_t kRopeWarp = 7;
  constexpr int64_t kRowBytes = 512;  // kFp8TwoPoolRowBytes
  using Float2 = AlignedVector<float, 2>;
  if (pid >= params.num_compress) return;
  const auto plan = params.plan_c[pid];
  if (plan.is_invalid()) return;  // uniform over the block, as is the compress role's return
  __syncthreads();                // the block's compressed row is in kv_output

  const uint32_t t = threadIdx.x;
  const uint32_t lane_id = t % kWarpThreads;
  const uint32_t real_warp = t / kWarpThreads;
  const int32_t position = plan.seq_len - s.compress_ratio;
  const int64_t out_loc = s.out_loc[plan.ragged_id];
  const float* input = static_cast<const float*>(params.kv_output) + static_cast<int64_t>(pid) * kHeadDim;
  const float* freqs_cis = s.freqs_cis + position * kRopeDim;

  __shared__ float partial_sums[8];
  Float2 in[2], wt[2], freq;
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const uint32_t tx = t + 128 * v;
    const uint32_t warp_id = real_warp + 4 * v;
    in[v].load(input, tx);
    wt[v].load(s.weight, tx);
    if (warp_id == kRopeWarp) freq.load(freqs_cis, lane_id);
    float sum_of_squares = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto fp32_input = in[v][i];
      sum_of_squares += fp32_input * fp32_input;
    }
    const auto warp_sum = warp::reduce_sum(sum_of_squares);
    if (lane_id == 0) partial_sums[warp_id] = warp_sum;
  }
  __syncthreads();
  const float sum_of_squares = warp::reduce_sum<8>(partial_sums[lane_id % 8]);
  const auto norm_factor = math::rsqrt(sum_of_squares / kHeadDim + s.eps);

  uint8_t* const value_ptr = s.kvcache + out_loc * kRowBytes;
#pragma unroll
  for (int v = 0; v < 2; ++v) {
    const uint32_t tx = t + 128 * v;
    const uint32_t warp_id = real_warp + 4 * v;
    Float2 data;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto fp32_input = in[v][i];
      const auto fp32_weight = wt[v][i];
      data[i] = fp32_input * norm_factor * fp32_weight;
    }
    if (warp_id == kRopeWarp) {
      const auto x_real = data[0];
      const auto x_imag = data[1];
      const auto freq_real = freq[0];
      const auto freq_imag = freq[1];
      data[0] = x_real * freq_real - x_imag * freq_imag;
      data[1] = x_real * freq_imag + x_imag * freq_real;
      const auto result = cast<bf16x2_t>(fp32x2_t{data[0], data[1]});
      const auto rope_ptr = s.kvcache_rope + out_loc * kRopeDim * 2;
      reinterpret_cast<bf16x2_t*>(rope_ptr)[lane_id] = result;
    } else {
      const auto x = cast<float>(cast<bf16_t>(data[0]));
      const auto y = cast<float>(cast<bf16_t>(data[1]));
      const auto abs_max = warp::reduce_max(fmaxf(fabs(x), fabs(y)));
      const auto scale_raw = fmaxf(1e-4f, abs_max) / kFP8E4M3Max;
      const auto scale_ue8m0 = deepseek_v4::fp8::cast_to_ue8m0(scale_raw);
      const auto inv_scale = deepseek_v4::fp8::inv_scale_ue8m0(scale_ue8m0);
      const auto result = deepseek_v4::fp8::pack_fp8(x * inv_scale, y * inv_scale);
      reinterpret_cast<fp8x2_e4m3_t*>(value_ptr)[tx] = result;
      if (lane_id == 0) {
        const auto scale_ptr = value_ptr + 448 + warp_id * 2;
        scale_ptr[0] = scale_ue8m0;
        scale_ptr[1] = scale_ue8m0;
      }
    }
  }
}

/// \brief Patch 02's compress + write launch with the norm/rope/store epilogue.
template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
C4_KERNEL void fused_flash_c4_prefill_write_store(
    const __grid_constant__ Compress4PrefillParams params, const __grid_constant__ C4StoreParams store) {
  static_assert(kHeadDim == 512 && std::is_same_v<OutFloat, float>, "the store epilogue is the latent's");
  const uint32_t num_c_blocks =
      (params.num_compress * C4Trait<kHeadDim>::kNumSplit + 128 / device::kWarpThreads - 1) / (128 / device::kWarpThreads);
  if (blockIdx.x < num_c_blocks) {
    flash_c4_prefill_role<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>(params, blockIdx.x);
    c4_store_epilogue(params, store, blockIdx.x);
  } else {
    write_c4_prefill_role<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>(params, blockIdx.x - num_c_blocks);
  }
}

/// \brief Aiter rmsnorm_rope_rotate_activation_fp4quant_kvcache's operands
/// (dim 128, rope 64, group 32, preshuffled scales, rotation on).
struct C4IdxStoreParams {
  const bf16_t* __restrict__ weight;    // [128] bf16 norm weight
  const bf16_t* __restrict__ cos;       // [rope_len, 32] bf16
  const bf16_t* __restrict__ sin;       // [rope_len, 32] bf16
  const int64_t* __restrict__ out_loc;  // [out_loc_len], by the plan's ragged id
  uint8_t* __restrict__ kvcache;        // fp4 payload [blocks, 1, 4, kv_block_size, 16]
  uint8_t* __restrict__ kscale;         // e8m0 scales [blocks, 1, 4, kv_block_size]
  float eps;
  int64_t rope_len;
  int64_t out_loc_len;
  int32_t kv_block_size;
  int32_t compress_ratio;
};

namespace c4_idx_store {

template <int kCtrl>
SGL_DEVICE float mov_dpp(float v) {  // aiter_dpp::move_dpp: all rows and banks, bound_ctrl off
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), kCtrl, 0xf, 0xf, false));
}

template <int kCtrl, int kBankMask>
SGL_DEVICE float upd_dpp(float old, float v) {  // opus::upd_dpp: bound_ctrl on
  return __builtin_bit_cast(
      float, __builtin_amdgcn_update_dpp(__builtin_bit_cast(int, old), __builtin_bit_cast(int, v), kCtrl, 0xf,
                                         kBankMask, true));
}

template <int kGroup>
SGL_DEVICE float swap_thread_data(float data) {  // aiter swap_thread_data for groups of 2 / 4 / 8
  if constexpr (kGroup == 2) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, data), 0xb1, 0xf, 0xf, true));
  } else if constexpr (kGroup == 4) {
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, data), 0x4e, 0xf, 0xf, true));
  } else {
    static_assert(kGroup == 8);
    float out;
    out = upd_dpp<260, 0b0101>(out, data);  // row_shl:4
    out = upd_dpp<276, 0b1010>(out, data);  // row_shr:4
    return out;
  }
}

SGL_DEVICE int64_t fp4_offset(int64_t block_idx, int32_t pos, int32_t packed_byte_idx, int32_t kv_block_size) {
  const int32_t k_tile = packed_byte_idx / 64;  // k_tiles = 1 at dim 128
  const int32_t rem = packed_byte_idx % 64;
  return block_idx * 4 * kv_block_size * 16 + static_cast<int64_t>(k_tile) * 4 * kv_block_size * 16 +
         static_cast<int64_t>(rem / 16) * kv_block_size * 16 + static_cast<int64_t>(pos) * 16 + rem % 16;
}

SGL_DEVICE int64_t scale_offset(int64_t block_idx, int32_t pos, int32_t group, int32_t kv_block_size) {
  const int32_t k_tile = group / 4;
  const int32_t group4 = group % 4;
  const int32_t sflat = (pos % 16) * (kv_block_size / 16) + pos / 16;
  return block_idx * 4 * kv_block_size + static_cast<int64_t>(k_tile) * 4 * kv_block_size +
         static_cast<int64_t>(group4) * kv_block_size + sflat;
}

SGL_DEVICE uint32_t pack_fp4_x8(const float* v, float scale) {
  uint32_t w = 0;
  w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(w, v[0], v[1], scale, 0);
  w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(w, v[2], v[3], scale, 1);
  w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(w, v[4], v[5], scale, 2);
  w = __builtin_amdgcn_cvt_scalef32_pk_fp4_f32(w, v[6], v[7], scale, 3);
  return w;
}

}  // namespace c4_idx_store

/// The fp4 index-K write of compress plans block_id * 4 + [0, 4) (this block's rows, already in kv_output as
/// bf16), as norm_rope_hadamard_rotate_activation_fp4quant_kvcache_kernel<bf16, fp4, true, 128, 16> computes it.
SGL_DEVICE void c4_idx_store_epilogue(const Compress4PrefillParams& params, const C4IdxStoreParams& s,
                                      const uint32_t block_id) {
#pragma clang fp reassociate(off)
  using namespace c4_idx_store;
  constexpr int kDim = 128;
  constexpr int kVec = 16;
  constexpr int kRopeHalf = 32;
  constexpr int kRopeStart = kDim - 2 * kRopeHalf;
  constexpr float kDimRsqrt = 0.08838834764831845f;
  __syncthreads();  // the block's compressed rows are in kv_output
  const uint32_t t = threadIdx.x;
  if (t >= 32) return;
  const uint32_t pid = block_id * 4 + t / 8;
  if (pid >= params.num_compress) return;  // uniform over the row's 8 lanes
  // prepare_fp4_k_write_metadata, prefill plan
  const auto plan = params.plan_c[pid];
  const int64_t seq_len = static_cast<int32_t>(plan.seq_len);
  const int64_t position = seq_len - s.compress_ratio;
  const int64_t ragged = plan.ragged_id;
  const bool valid = position >= 0 && position < s.rope_len && seq_len % s.compress_ratio == 0 &&
                     ragged < s.out_loc_len;
  const int64_t cache_slot = valid ? s.out_loc[ragged] : -1;
  if (cache_slot < 0) return;
  const int64_t block_idx = cache_slot / s.kv_block_size;
  const int32_t pos_in_block = static_cast<int32_t>(cache_slot % s.kv_block_size);
  const int col_offset = static_cast<int>(t % 8) * kVec;

  const bf16_t* in = static_cast<const bf16_t*>(params.kv_output) + static_cast<int64_t>(pid) * kDim + col_offset;
  float af[kVec];
  float w[kVec];
  float square_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < kVec; i++) {
    af[i] = static_cast<float>(in[i]);
    w[i] = static_cast<float>(s.weight[col_offset + i]);
    square_sum += af[i] * af[i];
  }
  square_sum = mov_dpp<0xb1>(square_sum) + square_sum;
  square_sum = mov_dpp<0x4e>(square_sum) + square_sum;
  square_sum = mov_dpp<0x141>(square_sum) + square_sum;
  const float rms_inv = rsqrtf(square_sum / static_cast<float>(kDim) + s.eps);
#pragma unroll
  for (int i = 0; i < kVec; i++) af[i] = af[i] * rms_inv;
#pragma unroll
  for (int i = 0; i < kVec; i++) af[i] = af[i] * w[i];

  if (col_offset >= kRopeStart) {
    const bf16_t* cos_ptr = s.cos + position * kRopeHalf;
    const bf16_t* sin_ptr = s.sin + position * kRopeHalf;
    const int freq_offset = (col_offset - kRopeStart) / 2;
#pragma unroll
    for (int i = 0; i < kVec / 2; i++) {
      const float x = af[2 * i];
      const float y = af[2 * i + 1];
      const float c = static_cast<float>(cos_ptr[freq_offset + i]);
      const float sn = static_cast<float>(sin_ptr[freq_offset + i]);
      af[2 * i] = x * c - y * sn;
      af[2 * i + 1] = y * c + x * sn;
    }
  }

  // Hadamard: in-thread butterflies over the 16 values, then across the row's 8 lanes
#pragma unroll
  for (int h = 1; h < kVec; h <<= 1) {
#pragma unroll
    for (int j = 0; j < kVec / 2; j++) {
      const int i0 = (j / h) * (2 * h) + j % h;
      const int i1 = i0 + h;
      const float x0 = af[i0];
      const float x1 = af[i1];
      af[i0] = x0 + x1;
      af[i1] = x0 - x1;
    }
  }
#define C4_IDX_INTER(G)                                   \
  _Pragma("unroll") for (int j = 0; j < kVec; j++) {      \
    const float x = swap_thread_data<G>(af[j]);           \
    if (threadIdx.x % G < G / 2) {                        \
      af[j] = af[j] + x;                                  \
    } else {                                              \
      af[j] = x - af[j];                                  \
    }                                                     \
  }
  C4_IDX_INTER(2)
  C4_IDX_INTER(4)
  C4_IDX_INTER(8)
#undef C4_IDX_INTER
#pragma unroll
  for (int i = 0; i < kVec; i++) af[i] = af[i] * kDimRsqrt;

  // fp4 e2m1 with an e8m0 scale per 32 values (2 lanes)
  constexpr float kFp4Max = 6.0f;
  const float eps_amax = kFp4Max * __builtin_bit_cast(float, 0x00800000u);
  float abs_max = eps_amax;
#pragma unroll
  for (int i = 0; i < kVec; i++) abs_max = fmaxf(abs_max, fabsf(af[i]));
  abs_max = fmaxf(mov_dpp<0xb1>(abs_max), abs_max);
  constexpr float kInvFp4Max = 1.0f / kFp4Max;
  const uint32_t u32 = __builtin_bit_cast(uint32_t, abs_max * kInvFp4Max);
  uint8_t scale_e8m0 = (u32 >> 23) & 0xff;
  if (scale_e8m0 != 0xff && (u32 & 0x7fffff)) scale_e8m0 += 1;
  const float scale_f32 = __builtin_bit_cast(float, static_cast<uint32_t>(scale_e8m0) << 23);
  if (threadIdx.x % 2 == 0) {
    s.kscale[scale_offset(block_idx, pos_in_block, col_offset / 32, s.kv_block_size)] = scale_e8m0;
  }
  const int64_t byte_offset = fp4_offset(block_idx, pos_in_block, col_offset / 2, s.kv_block_size);
  *reinterpret_cast<uint32_t*>(s.kvcache + byte_offset) = pack_fp4_x8(af, scale_f32);
  *reinterpret_cast<uint32_t*>(s.kvcache + byte_offset + 4) = pack_fp4_x8(af + 8, scale_f32);
}

/// \brief Patch 02's compress + write launch with the fp4 index-K epilogue.
template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
C4_KERNEL void fused_flash_c4_prefill_write_idxstore(
    const __grid_constant__ Compress4PrefillParams params, const __grid_constant__ C4IdxStoreParams store) {
  static_assert(kHeadDim == 128 && std::is_same_v<OutFloat, bf16_t>, "the fp4 index-K epilogue is the indexer's");
  static_assert(C4Trait<kHeadDim>::kNumSplit == 1 && device::kWarpThreads == 32, "4 rows a 128-thread block");
  const uint32_t num_c_blocks =
      (params.num_compress * C4Trait<kHeadDim>::kNumSplit + 128 / device::kWarpThreads - 1) / (128 / device::kWarpThreads);
  if (blockIdx.x < num_c_blocks) {
    flash_c4_prefill_role<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>(params, blockIdx.x);
    c4_idx_store_epilogue(params, store, blockIdx.x);
  } else {
    write_c4_prefill_role<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>(params, blockIdx.x - num_c_blocks);
  }
}

/// \brief The host entries: a prefill plan's compress + state write with the store epilogue of the latent
/// (head 512, fp32 out) or of the indexer's fp4 index-K (head 128, bf16 out).
template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
struct FlashCompress4Kernel {
  static constexpr uint32_t kBlockSize = 128;
  static constexpr uint32_t kWarpsPerBlock = kBlockSize / device::kWarpThreads;
  using Trait = C4Trait<kHeadDim>;

  /// \brief The plan's operands, checked; num_q_tokens out.
  static Compress4PrefillParams prefill_params(
      const tvm::ffi::TensorView kv_buffer,
      const tvm::ffi::TensorView kv_input,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView ape,
      const tvm::ffi::TensorView plan_c_,
      const tvm::ffi::TensorView plan_w_,
      host::SymbolicDevice& device_,
      uint32_t& num_q_tokens) {
    using namespace host;
    auto N = SymbolicSize{"num_q_tokens"};
    auto C = SymbolicSize{"num_c_plans"};
    auto W = SymbolicSize{"num_w_plans"};
    TensorMatcher({-1, 4, Trait::kElementSize}).with_dtype<BufferFloat>().with_device(device_).verify(kv_buffer);
    TensorMatcher({N, Trait::kElementSize}).with_dtype<SrcFloat>().with_device(device_).verify(kv_input);
    TensorMatcher({C, kHeadDim}).with_dtype<OutFloat>().with_device(device_).verify(kv_output);
    TensorMatcher({8, kHeadDim}).with_dtype<InputFloat>().with_device(device_).verify(ape);
    const auto plan_c = compress::verify_plan_c(plan_c_, C, device_);
    const auto plan_w = compress::verify_plan_w(plan_w_, W, device_);
    num_q_tokens = static_cast<uint32_t>(N.unwrap());
    const auto params = Compress4PrefillParams{
        .kv_buffer = kv_buffer.data_ptr(),
        .kv_input = kv_input.data_ptr(),
        .kv_output = kv_output.data_ptr(),
        .score_bias = ape.data_ptr(),
        .plan_c = plan_c,
        .plan_w = plan_w,
        .num_compress = static_cast<uint32_t>(C.unwrap()),
        .num_write = static_cast<uint32_t>(W.unwrap()),
    };
    RuntimeCheck(num_q_tokens >= params.num_write, "invalid prefill plan: num_q < num_w");
    return params;
  }

  template <typename Kernel, typename Store>
  static void launch(Kernel kernel, const Compress4PrefillParams& params, const Store& store, DLDevice device) {
    const auto num_c_blocks = host::div_ceil(params.num_compress * Trait::kNumSplit, kWarpsPerBlock);
    if (const auto num_blocks = num_c_blocks + host::div_ceil(params.num_write * Trait::kNumSplit, kWarpsPerBlock)) {
      host::LaunchKernel(num_blocks, kBlockSize, device).enable_pdl(kUsePDL)(kernel, params, store);
    }
  }

  static void run_prefill_fused_idxstore(
      const tvm::ffi::TensorView kv_buffer,
      const tvm::ffi::TensorView kv_input,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView ape,
      const tvm::ffi::TensorView plan_c_,
      const tvm::ffi::TensorView plan_w_,
      const tvm::ffi::TensorView norm_weight,  // [128] bf16
      const double eps,
      const tvm::ffi::TensorView cos,          // [rope_len, 32] bf16
      const tvm::ffi::TensorView sin,          // [rope_len, 32] bf16
      const tvm::ffi::TensorView out_loc,      // [-1] int64, by ragged id
      const tvm::ffi::TensorView kvcache,      // fp4 payload (uint8 view)
      const tvm::ffi::TensorView kscale,       // e8m0 scales (uint8 view)
      const int64_t kv_block_size,
      const int64_t compress_ratio) {
    using namespace host;
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    uint32_t num_q_tokens;
    const auto params = prefill_params(kv_buffer, kv_input, kv_output, ape, plan_c_, plan_w_, device_, num_q_tokens);
    auto R = SymbolicSize{"rope_len"};
    TensorMatcher({kHeadDim}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);
    TensorMatcher({R, 32}).with_strides({32, 1}).with_dtype<bf16_t>().with_device(device_).verify(cos);
    TensorMatcher({R, 32}).with_strides({32, 1}).with_dtype<bf16_t>().with_device(device_).verify(sin);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(out_loc);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device_).verify(kvcache);
    TensorMatcher({-1}).with_dtype<uint8_t>().with_device(device_).verify(kscale);
    RuntimeCheck(kv_block_size % 16 == 0, "kv_block_size ", kv_block_size);
    const auto store = C4IdxStoreParams{
        .weight = static_cast<const bf16_t*>(norm_weight.data_ptr()),
        .cos = static_cast<const bf16_t*>(cos.data_ptr()),
        .sin = static_cast<const bf16_t*>(sin.data_ptr()),
        .out_loc = static_cast<const int64_t*>(out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(kvcache.data_ptr()),
        .kscale = static_cast<uint8_t*>(kscale.data_ptr()),
        .eps = static_cast<float>(eps),
        .rope_len = R.unwrap(),
        .out_loc_len = out_loc.size(0),
        .kv_block_size = static_cast<int32_t>(kv_block_size),
        .compress_ratio = static_cast<int32_t>(compress_ratio),
    };
    launch(fused_flash_c4_prefill_write_idxstore<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>,
           params, store, device_.unwrap());
  }

  static void run_prefill_fused_store(
      const tvm::ffi::TensorView kv_buffer,
      const tvm::ffi::TensorView kv_input,
      const tvm::ffi::TensorView kv_output,
      const tvm::ffi::TensorView ape,
      const tvm::ffi::TensorView plan_c_,
      const tvm::ffi::TensorView plan_w_,
      const tvm::ffi::TensorView norm_weight,   // [512] fp32
      const double eps,
      const tvm::ffi::TensorView freqs_cis,     // [-1, 64] fp32
      const tvm::ffi::TensorView out_loc,       // [>= num_q_tokens] int64
      const tvm::ffi::TensorView kvcache,       // [slots, 512] uint8
      const tvm::ffi::TensorView kvcache_rope,  // [slots, 128] uint8
      const int64_t compress_ratio) {
    using namespace host;
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    uint32_t num_q_tokens;
    const auto params = prefill_params(kv_buffer, kv_input, kv_output, ape, plan_c_, plan_w_, device_, num_q_tokens);
    TensorMatcher({kHeadDim}).with_dtype<float>().with_device(device_).verify(norm_weight);
    TensorMatcher({-1, 64}).with_dtype<float>().with_device(device_).verify(freqs_cis);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(out_loc);
    TensorMatcher({-1, 512}).with_strides({512, 1}).with_dtype<uint8_t>().with_device(device_).verify(kvcache);
    TensorMatcher({-1, 128}).with_strides({128, 1}).with_dtype<uint8_t>().with_device(device_).verify(kvcache_rope);
    RuntimeCheck(kvcache_rope.size(0) == kvcache.size(0), "the two pools share the row index");
    RuntimeCheck(out_loc.size(0) >= static_cast<int64_t>(num_q_tokens), "out_loc is indexed by ragged id");
    const auto store = C4StoreParams{
        .weight = static_cast<const float*>(norm_weight.data_ptr()),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .out_loc = static_cast<const int64_t*>(out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(kvcache.data_ptr()),
        .kvcache_rope = static_cast<uint8_t*>(kvcache_rope.data_ptr()),
        .eps = static_cast<float>(eps),
        .compress_ratio = static_cast<uint32_t>(compress_ratio),
    };
    launch(fused_flash_c4_prefill_write_store<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>,
           params, store, device_.unwrap());
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

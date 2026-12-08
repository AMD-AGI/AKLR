/**
 * \brief DeepSeek-V4 C128 compression for a verify step: SGLang v0.5.23's c128_v2.cuh cut to its prefill (verify)
 * plan, the kv_score read as bf16 into the fp32 math (SrcFloat), and compress + state write + store in one launch.
 * Device code (c128_forward, the roles, the epilogue) is shared with c128_post_gemm.cuh.
 *
 * Buffers:
 *
 * kv_buffer: [num_indices, 128, head_dim * 2]
 * - last dimension layout: | kv | score |
 * kv_input: [batch_size, head_dim * 2]
 * kv_output: [batch_size, head_dim]
 * score_bias (ape): [128, head_dim]
 * plan_c/plan_w: [variable length]
 *
 * For prefill, batch_size = num_q_tokens
 */

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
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

/// \brief Block-level configuration shared by all C128 kernels (independent of head_dim).
struct C128Config {
  /// \brief Each thread loads/stores this many elements (split along head_dim).
  static constexpr int32_t kTileElements = 2;
  /// \brief Each warp handles this many elements (split along the softmax dim of 128).
  static constexpr int32_t kElementsPerWarp = 8;
  static constexpr uint32_t kNumWarps = 128 / kElementsPerWarp;
  static constexpr uint32_t kBlockSize = device::kWarpThreads * kNumWarps;
  /// \brief Block size used by the prefill write kernel (one warp per write plan tile).
  static constexpr uint32_t kWriteBlockSize = 128;
  static constexpr uint32_t kNumWriteWarps = kWriteBlockSize / device::kWarpThreads;
  /// \brief Per-warp scratch buffer used to stage partial softmax results before the
  /// final block-level reduction. Padded to avoid bank conflicts.
  using SharedStorage = device::AlignedVector<float, kTileElements>;
  using SharedBuffer = SharedStorage[kNumWarps][device::kWarpThreads];
};

template <int64_t kHeadDim_>
struct C128Trait : public C128Config {
  static constexpr int64_t kTileDim = kTileElements * device::kWarpThreads;  // 64
  static constexpr int64_t kHeadDim = kHeadDim_;
  static constexpr int64_t kScoreOffset = kHeadDim;
  static constexpr int64_t kElementSize = kHeadDim * 2;
  static constexpr int64_t kPageElementSize = 128 * kElementSize;  // page size = 128
  static constexpr uint32_t kNumSplit = kHeadDim / kTileDim;
  static_assert(kHeadDim % kTileDim == 0);
};

/// \brief Need to reduce register usage to increase occupancy
#define C128_KERNEL __global__ __launch_bounds__(C128Config::kBlockSize, 2)

struct Compress128PrefillParams {
  void* __restrict__ kv_buffer;
  const void* __restrict__ kv_input;
  void* __restrict__ kv_output;
  const void* __restrict__ score_bias;
  const PlanC* __restrict__ plan_c;
  const PlanW* __restrict__ plan_w;
  uint32_t num_compress;
  uint32_t num_write;
};

template <typename Trait, bool kUsePDL, typename BufferFloat, typename InputFloat, typename OutFloat,
          typename SrcFloat = InputFloat>
SGL_DEVICE void c128_forward(
    const BufferFloat* kv_buf,  // [128n, 128n + 127]
    const SrcFloat* kv_src,     // ragged pointer at position = 128n + 127
    OutFloat* kv_out,
    const InputFloat* score_bias,
    const int32_t buffer_len) {
  using namespace device;

  constexpr uint32_t kTileElements = Trait::kTileElements;
  constexpr uint32_t kElementsPerWarp = Trait::kElementsPerWarp;
  constexpr uint32_t kNumWarps = Trait::kNumWarps;

  const auto warp_id = threadIdx.x / kWarpThreads;
  const auto lane_id = threadIdx.x % kWarpThreads;

  /// NOTE: part 1: load kv + score
  using StorageIn = AlignedVector<InputFloat, kTileElements>;
  const auto gmem_in = tile::Memory<StorageIn>{lane_id, kWarpThreads};
  StorageIn kv[kElementsPerWarp];
  StorageIn score[kElementsPerWarp];
  StorageIn bias[kElementsPerWarp];

  // kv_src read as SrcFloat, held as InputFloat (exact when SrcFloat is the narrower type)
  using StorageSrc = AlignedVector<SrcFloat, kTileElements>;
  const auto gmem_src = tile::Memory<StorageSrc>{lane_id, kWarpThreads};
  const auto load_src = [&](const SrcFloat* p) -> StorageIn {
    if constexpr (std::is_same_v<SrcFloat, InputFloat>) {
      return gmem_in.load(p);
    } else {
      const auto t = gmem_src.load(p);
      StorageIn r;
#pragma unroll
      for (uint32_t k = 0; k < kTileElements; ++k) r[k] = cast<InputFloat>(t[k]);
      return r;
    }
  };
  const int32_t warp_offset = warp_id * kElementsPerWarp;

#pragma unroll
  for (int32_t i = 0; i < kElementsPerWarp; ++i) {
    const int32_t j = i + warp_offset;
    bias[i] = gmem_in.load(score_bias + j * Trait::kHeadDim);
  }

  const auto kv_start = kv_src - 127 * Trait::kElementSize;  // point to start

  if constexpr (std::is_same_v<BufferFloat, InputFloat> && std::is_same_v<SrcFloat, InputFloat>) {
#pragma unroll
    for (int32_t i = 0; i < kElementsPerWarp; ++i) {
      const int32_t j = i + warp_offset;
      __builtin_assume(j < 128);
      const auto src = j < buffer_len ? kv_buf : kv_start;
      kv[i] = gmem_in.load(src + j * Trait::kElementSize);
      score[i] = gmem_in.load(src + j * Trait::kElementSize + Trait::kScoreOffset);
    }
  } else if constexpr (!std::is_same_v<SrcFloat, InputFloat>) {  // narrower kv_src: one load a row, no branch
    static_assert(sizeof(BufferFloat) == 4 && sizeof(SrcFloat) == 2 && std::is_same_v<InputFloat, float>);
    static_assert(kTileElements == 2);
    using Raw = AlignedVector<uint32_t, 2>;  // 2 fp32, or 4 bf16 (this lane's 2 and a neighbour's)
    const uint32_t half = lane_id & 1;
#pragma unroll
    for (int32_t i = 0; i < kElementsPerWarp; ++i) {
      const int32_t j = i + warp_offset;
      __builtin_assume(j < 128);
      const bool from_buf = j < buffer_len;
      const auto buf_row = reinterpret_cast<const Raw*>(kv_buf + j * Trait::kElementSize) + lane_id;
      const auto src_row = reinterpret_cast<const Raw*>(from_buf ? kv_src : kv_start + j * Trait::kElementSize);
      const auto src_score = reinterpret_cast<const Raw*>(
          (from_buf ? kv_src : kv_start + j * Trait::kElementSize) + Trait::kScoreOffset);
      const Raw rk = *(from_buf ? buf_row : src_row + (lane_id >> 1));
      const Raw rs = *(from_buf ? buf_row + Trait::kScoreOffset / 2 : src_score + (lane_id >> 1));
      const uint32_t wk = half ? rk[1] : rk[0];  // a select: rk[half] goes through LDS
      const uint32_t ws = half ? rs[1] : rs[0];
      kv[i][0] = from_buf ? __uint_as_float(rk[0]) : __uint_as_float(wk << 16);
      kv[i][1] = from_buf ? __uint_as_float(rk[1]) : __uint_as_float(wk & 0xffff0000u);
      score[i][0] = from_buf ? __uint_as_float(rs[0]) : __uint_as_float(ws << 16);
      score[i][1] = from_buf ? __uint_as_float(rs[1]) : __uint_as_float(ws & 0xffff0000u);
    }
  } else {  // mixed dtype
    using StorageBuffer = AlignedVector<BufferFloat, Trait::kTileElements>;
    const auto gmem_buffer = tile::Memory<StorageBuffer>{lane_id, kWarpThreads};

#pragma unroll
    for (int32_t i = 0; i < kElementsPerWarp; ++i) {
      const int32_t j = i + warp_offset;
      __builtin_assume(j < 128);
      if (j < buffer_len) {
        const auto src = kv_buf + j * Trait::kElementSize;
        const auto kv_tmp = gmem_buffer.load(src);
        const auto score_tmp = gmem_buffer.load(src + Trait::kScoreOffset);
#pragma unroll
        for (int32_t k = 0; k < kTileElements; ++k) {
          kv[i][k] = cast<InputFloat>(kv_tmp[k]);
          score[i][k] = cast<InputFloat>(score_tmp[k]);
        }
      } else {
        const auto src = kv_start + j * Trait::kElementSize;
        kv[i] = load_src(src);
        score[i] = load_src(src + Trait::kScoreOffset);
      }
    }
  }

  /// NOTE: part 2: per-warp partial softmax (online softmax stats + weighted sum)
  using SharedBuffer = typename Trait::SharedBuffer;
  using TmpStorage = typename Trait::SharedStorage;
  __shared__ SharedBuffer s_local_val_max;
  __shared__ SharedBuffer s_local_exp_sum;
  __shared__ SharedBuffer s_local_product;

  TmpStorage tmp_val_max;
  TmpStorage tmp_exp_sum;
  TmpStorage tmp_product;

  float score_fp32[kTileElements][kElementsPerWarp];

  // convert to fp32 and apply bias first
#pragma unroll
  for (int32_t i = 0; i < kTileElements; ++i) {
#pragma unroll
    for (int32_t j = 0; j < kElementsPerWarp; ++j) {
      score_fp32[i][j] = cast<float>(score[j][i]) + cast<float>(bias[j][i]);
    }
  }

#pragma unroll
  for (int32_t i = 0; i < kTileElements; ++i) {
    const auto& score = score_fp32[i];
    float max_value = score[0];
#pragma unroll
    for (int32_t j = 1; j < kElementsPerWarp; ++j) {
      max_value = fmaxf(max_value, score[j]);
    }

    float sum_exp_value = 0.0f;
    float sum_product = 0.0f;
#pragma unroll
    for (int32_t j = 0; j < kElementsPerWarp; ++j) {
      const auto exp_score = __expf(score[j] - max_value);
      if constexpr (std::is_same_v<SrcFloat, InputFloat>) {
        sum_product += cast<float>(kv[j][i]) * exp_score;
      } else {
        sum_product = __builtin_fmaf(cast<float>(kv[j][i]), exp_score, sum_product);
      }
      sum_exp_value += exp_score;
    }

    tmp_val_max[i] = max_value;
    tmp_exp_sum[i] = sum_exp_value;
    tmp_product[i] = sum_product;
  }

  // naturally aligned, so no bank conflict
  s_local_val_max[warp_id][lane_id] = tmp_val_max;
  s_local_exp_sum[warp_id][lane_id] = tmp_exp_sum;
  s_local_product[warp_id][lane_id] = tmp_product;

  __syncthreads();

  PDLTriggerSecondary<kUsePDL>();

  /// NOTE: part 3: final reduction + write-back.
  /// Only the first `kTileElements` warps participate; each thread reduces over
  /// `kNumWarps` partial values entirely in registers and writes one output element.
  /// The remaining warps exit early, freeing issue slots and avoiding redundant writes.
  if (warp_id < kTileElements) {
    const uint32_t tx = threadIdx.x;
    const uint32_t local_lane_id = tx / kTileElements;  // [0, kWarpThreads)
    const uint32_t local_tile_id = tx % kTileElements;  // [0, kTileElements)

    float local_val_max[kNumWarps];
    float local_exp_sum[kNumWarps];
    float local_product[kNumWarps];
#pragma unroll
    for (uint32_t i = 0; i < kNumWarps; ++i) {
      local_val_max[i] = s_local_val_max[i][local_lane_id][local_tile_id];
      local_exp_sum[i] = s_local_exp_sum[i][local_lane_id][local_tile_id];
      local_product[i] = s_local_product[i][local_lane_id][local_tile_id];
    }

    float global_max = local_val_max[0];
#pragma unroll
    for (uint32_t i = 1; i < kNumWarps; ++i) {
      global_max = fmaxf(global_max, local_val_max[i]);
    }

    float global_exp_sum = 0.0f;
    float global_product = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kNumWarps; ++i) {
      const auto exp_val = __expf(local_val_max[i] - global_max);
      global_exp_sum += local_exp_sum[i] * exp_val;
      global_product += local_product[i] * exp_val;
    }
    kv_out[tx] = cast<OutFloat>(global_product / global_exp_sum);
  }
}

// compress kernel
template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
SGL_DEVICE void flash_c128_prefill_role(const Compress128PrefillParams& params, const uint32_t block_id) {
  using namespace device;
  using Trait = C128Trait<kHeadDim>;

  const uint32_t global_pid = block_id / Trait::kNumSplit;  // plan id
  const uint32_t global_sid = block_id % Trait::kNumSplit;  // split id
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
  const auto kv_buf = kv_buffer + plan.read_page_1 * Trait::kPageElementSize;
  PDLWaitPrimary<kUsePDL>();
  c128_forward<Trait, kUsePDL, BufferFloat, InputFloat, OutFloat, SrcFloat>(kv_buf, kv_src, kv_out, score_bias, plan.buffer_len);
}

template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
SGL_DEVICE void write_c128_prefill_role(const Compress128PrefillParams& params, const uint32_t block_id) {
  using namespace device;
  using Trait = C128Trait<kHeadDim>;
  using StorageInput = AlignedVector<SrcFloat, Trait::kTileElements>;

  const uint32_t global_tid = block_id * blockDim.x + threadIdx.x;
  const uint32_t global_wid = global_tid / kWarpThreads;      // warp id
  const uint32_t global_pid = global_wid / Trait::kNumSplit;  // plan id
  const uint32_t global_sid = global_wid % Trait::kNumSplit;  // split id
  // split the contiguous `kHeadDim * 2` into `kNumSplit` tiles
  // each warp handles 1 contiguous tile (in contrast, decode handle the strided head_dim)
  const int64_t split_offset = global_sid * (Trait::kTileDim * 2);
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
  StorageInput data[2];
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    data[i] = gmem_input.load(kv_src, i);
  }

  if constexpr (std::is_same_v<BufferFloat, SrcFloat>) {
    PDLTriggerSecondary<kUsePDL>();
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      gmem_input.store(kv_buf, data[i], i);
    }
  } else {
    using StorageBuffer = AlignedVector<BufferFloat, Trait::kTileElements>;
    const auto gmem_buffer = tile::Memory<StorageBuffer>::warp();

    StorageBuffer data_cast[2];
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
#pragma unroll
      for (int32_t j = 0; j < Trait::kTileElements; ++j) {
        data_cast[i][j] = cast<BufferFloat>(data[i][j]);
      }
    }
    PDLTriggerSecondary<kUsePDL>();
#pragma unroll
    for (int32_t i = 0; i < 2; ++i) {
      gmem_buffer.store(kv_buf, data_cast[i], i);
    }
  }
}

/// \brief Fused_norm_rope_flashmla's operands (fp8 two-pool, page size 1),
/// plus the per-plan arrival counters (zero, and left zero).
struct C128StoreParams {
  const float* __restrict__ weight;
  const float* __restrict__ freqs_cis;
  const int64_t* __restrict__ out_loc;
  uint8_t* __restrict__ kvcache;
  uint8_t* __restrict__ kvcache_rope;
  uint32_t* __restrict__ counters;
  float eps;
  uint32_t compress_ratio;
};

/// After a compress block stored its 64 values of plan `pid`, the plan's last block runs
/// fused_norm_rope_flashmla<float, CompressExtend, 0, false, V4, *, true> on the row with threads 0..255.
template <uint32_t kNumSplit>
SGL_DEVICE void c128_store_epilogue(const Compress128PrefillParams& params, const C128StoreParams& s, const uint32_t pid) {
  using namespace device;
  constexpr int64_t kHeadDim = 512;
  constexpr int64_t kRopeDim = 64;
  constexpr uint32_t kRopeWarp = 7;
  constexpr int64_t kRowBytes = 512;
  using Float2 = AlignedVector<float, 2>;
  if (pid >= params.num_compress) return;
  const auto plan = params.plan_c[pid];
  if (plan.is_invalid()) return;  // uniform over the block, as is the compress role's return

  __shared__ uint32_t s_last;
  __syncthreads();  // this block's values are stored
  if (threadIdx.x == 0) {
    __threadfence();
    const uint32_t arrived = atomicAdd(&s.counters[pid], 1u);
    s_last = arrived == kNumSplit - 1;
    if (s_last) s.counters[pid] = 0;
  }
  __syncthreads();
  if (!s_last) return;
  __threadfence();  // the other blocks' values

  const uint32_t tx = threadIdx.x;
  const bool active = tx < 256;
  const uint32_t warp_id = tx / kWarpThreads;
  const uint32_t lane_id = tx % kWarpThreads;
  const int32_t position = plan.seq_len - s.compress_ratio;
  const int64_t out_loc = s.out_loc[plan.ragged_id];
  const float* input = static_cast<const float*>(params.kv_output) + static_cast<int64_t>(pid) * kHeadDim;
  const float* freqs_cis = s.freqs_cis + position * kRopeDim;

  __shared__ float partial_sums[8];
  Float2 data, freq, input_vec, weight_vec;
  if (active) {
    input_vec.load(input, tx);
    weight_vec.load(s.weight, tx);
    if (warp_id == kRopeWarp) freq.load(freqs_cis, lane_id);
    float sum_of_squares = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto fp32_input = input_vec[i];
      sum_of_squares += fp32_input * fp32_input;
    }
    const auto warp_sum = warp::reduce_sum(sum_of_squares);
    if (lane_id == 0) partial_sums[warp_id] = warp_sum;
  }
  __syncthreads();
  if (!active) return;
  const float sum_of_squares = warp::reduce_sum<8>(partial_sums[lane_id % 8]);
  const auto norm_factor = math::rsqrt(sum_of_squares / kHeadDim + s.eps);
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const auto fp32_input = input_vec[i];
    const auto fp32_weight = weight_vec[i];
    data[i] = fp32_input * norm_factor * fp32_weight;
  }
  uint8_t* const value_ptr = s.kvcache + out_loc * kRowBytes;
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

/// \brief Patch 02's C128 launch with the norm/rope/store epilogue.
template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
C128_KERNEL void fused_flash_c128_prefill_write_store(
    const __grid_constant__ Compress128PrefillParams params, const __grid_constant__ C128StoreParams store) {
  static_assert(kHeadDim == 512 && std::is_same_v<OutFloat, float>, "the store epilogue is the latent's");
  constexpr uint32_t kNumSplit = C128Trait<kHeadDim>::kNumSplit;
  const uint32_t num_c_blocks = params.num_compress * kNumSplit;
  if (blockIdx.x < num_c_blocks) {
    flash_c128_prefill_role<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>(params, blockIdx.x);
    c128_store_epilogue<kNumSplit>(params, store, blockIdx.x / kNumSplit);
  } else {
    write_c128_prefill_role<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>(params, blockIdx.x - num_c_blocks);
  }
}

/// \brief The host entry: a prefill plan's compress + state write with the latent's store epilogue (head 512).
template <int64_t kHeadDim, typename BufferFloat, typename InputFloat, typename OutFloat, bool kUsePDL,
          typename SrcFloat = InputFloat>
struct FlashCompress128Kernel {
  using Trait = C128Trait<kHeadDim>;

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
      const tvm::ffi::TensorView counters,      // [>= num_c_plans] int32, zero
      const int64_t compress_ratio) {
    using namespace host;
    static_assert(kHeadDim == 512 && std::is_same_v<OutFloat, float>, "the store epilogue is the fp32 latent's");
    auto N = SymbolicSize{"num_q_tokens"};
    auto C = SymbolicSize{"num_c_plans"};
    auto W = SymbolicSize{"num_w_plans"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({-1, 128, Trait::kElementSize}).with_dtype<BufferFloat>().with_device(device_).verify(kv_buffer);
    TensorMatcher({N, Trait::kElementSize}).with_dtype<SrcFloat>().with_device(device_).verify(kv_input);
    TensorMatcher({C, kHeadDim}).with_dtype<OutFloat>().with_device(device_).verify(kv_output);
    TensorMatcher({128, kHeadDim}).with_dtype<InputFloat>().with_device(device_).verify(ape);
    TensorMatcher({kHeadDim}).with_dtype<float>().with_device(device_).verify(norm_weight);
    TensorMatcher({-1, 64}).with_dtype<float>().with_device(device_).verify(freqs_cis);
    TensorMatcher({-1}).with_dtype<int64_t>().with_device(device_).verify(out_loc);
    TensorMatcher({-1, 512}).with_strides({512, 1}).with_dtype<uint8_t>().with_device(device_).verify(kvcache);
    TensorMatcher({-1, 128}).with_strides({128, 1}).with_dtype<uint8_t>().with_device(device_).verify(kvcache_rope);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(counters);
    const auto plan_c = compress::verify_plan_c(plan_c_, C, device_);
    const auto plan_w = compress::verify_plan_w(plan_w_, W, device_);
    const auto num_q_tokens = static_cast<uint32_t>(N.unwrap());
    const auto num_c = static_cast<uint32_t>(C.unwrap());
    const auto num_w = static_cast<uint32_t>(W.unwrap());
    RuntimeCheck(num_q_tokens >= num_w, "invalid prefill plan: num_q < num_w");
    RuntimeCheck(kvcache_rope.size(0) == kvcache.size(0), "the two pools share the row index");
    RuntimeCheck(out_loc.size(0) >= static_cast<int64_t>(num_q_tokens), "out_loc is indexed by ragged id");
    RuntimeCheck(counters.size(0) >= static_cast<int64_t>(num_c), "a counter a compress plan");
    const auto params = Compress128PrefillParams{
        .kv_buffer = kv_buffer.data_ptr(),
        .kv_input = kv_input.data_ptr(),
        .kv_output = kv_output.data_ptr(),
        .score_bias = ape.data_ptr(),
        .plan_c = plan_c,
        .plan_w = plan_w,
        .num_compress = num_c,
        .num_write = num_w,
    };
    const auto store = C128StoreParams{
        .weight = static_cast<const float*>(norm_weight.data_ptr()),
        .freqs_cis = static_cast<const float*>(freqs_cis.data_ptr()),
        .out_loc = static_cast<const int64_t*>(out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(kvcache.data_ptr()),
        .kvcache_rope = static_cast<uint8_t*>(kvcache_rope.data_ptr()),
        .counters = static_cast<uint32_t*>(counters.data_ptr()),
        .eps = static_cast<float>(eps),
        .compress_ratio = static_cast<uint32_t>(compress_ratio),
    };
    if (const auto num_blocks = num_c * Trait::kNumSplit + div_ceil(num_w * Trait::kNumSplit, Trait::kNumWarps)) {
      LaunchKernel(num_blocks, Trait::kBlockSize, device_.unwrap())
          .enable_pdl(kUsePDL)(fused_flash_c128_prefill_write_store<kHeadDim, BufferFloat, InputFloat, OutFloat, kUsePDL, SrcFloat>,
                               params, store);
    }
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

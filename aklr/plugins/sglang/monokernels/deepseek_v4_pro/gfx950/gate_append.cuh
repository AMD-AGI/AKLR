/// \file gate_append.cuh
/// \brief DeepSeek-V4 MoE router gate with the shared-expert append.
///
/// One launch for what aiter's topk_gating (sqrtsoftplus, 384 experts) followed by sglang's
/// fused_append_shared_experts compute: per token, the top-k of sqrtsoftplus(logit) + bias, weights the
/// unbiased scores (renormalized, times routed_scaling_factor), then `num_shared` shared-expert columns
/// (id shared_base + s, weight shared_weight). Rows at or past *num_valid_rows are padding: routed ids 0,
/// every weight 0, shared ids as for any row (what the append's HAS_PADDING writes).
///
/// The routed part is aiter's topk_gating_kernel_opt for 384 experts on a 64-lane wave, op for op (load,
/// score, bias, the 6-element select-form sorting network of gfx950, the warp argmax k-way merge, renorm),
/// so its ids and weights are bitwise aiter's, ties included. The warp max is a shuffle tree instead of
/// aiter's DPP chain: max is exact and NaN-free here (NaN selection scores are mapped to -inf first).
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace dsv4_gate {

constexpr int kWave = 64;
constexpr int kExperts = 384;
constexpr int kEPT = kExperts / kWave;  // 6
constexpr float kLogitClamp = FLT_MAX;
constexpr float kRenormFloor = 1e-20f;

// aiter compute_score<SCORE_SQRTSOFTPLUS, SELECT=false>
__device__ __forceinline__ float score_sqrtsoftplus(float x) {
  if (x > kLogitClamp) x = kLogitClamp;
  const float sp = x > 20.0f ? x : log2f(1.0f + exp2f(x * 1.4426950408889634f)) * 0.6931471805599453f;
  return sqrtf(sp);
}

// aiter cas_desc<SELECT=true>
__device__ __forceinline__ void cas(float* v, float* o, int* id, int i, int j) {
  const bool sw = v[i] < v[j];
  const float vi = v[i], vj = v[j];
  const float oi = o[i], oj = o[j];
  const int ii = id[i], ij = id[j];
  v[i] = sw ? vj : vi;
  v[j] = sw ? vi : vj;
  o[i] = sw ? oj : oi;
  o[j] = sw ? oi : oj;
  id[i] = sw ? ij : ii;
  id[j] = sw ? ii : ij;
}

// aiter sort_network_desc<6>: the 12-comparator network
__device__ __forceinline__ void sort6(float* v, float* o, int* id) {
  cas(v, o, id, 0, 1);
  cas(v, o, id, 2, 3);
  cas(v, o, id, 4, 5);
  cas(v, o, id, 0, 2);
  cas(v, o, id, 1, 4);
  cas(v, o, id, 3, 5);
  cas(v, o, id, 0, 1);
  cas(v, o, id, 2, 3);
  cas(v, o, id, 4, 5);
  cas(v, o, id, 1, 2);
  cas(v, o, id, 3, 4);
  cas(v, o, id, 2, 3);
}

// aiter warpReduceMax_softplus: the wave max, and idx from the lowest lane holding it
__device__ __forceinline__ void wave_argmax(float& val, int& idx) {
  float m = val;
#pragma unroll
  for (int s = kWave / 2; s > 0; s >>= 1) m = fmaxf(m, __shfl_xor(m, s, kWave));
  const uint64_t mask = __ballot(val == m);
  const int win = mask != 0 ? __builtin_ctzll(mask) : 0;
  idx = __builtin_amdgcn_readlane(idx, win);
  val = m;
}

struct Params {
  const bf16_t* __restrict__ gating;  // [num_tokens, gating_stride], 384 routed logits
  const bf16_t* __restrict__ bias;    // [384]
  float* __restrict__ weights;        // [num_tokens, topk + num_shared]
  int32_t* __restrict__ ids;          // [num_tokens, topk + num_shared]
  const void* __restrict__ num_valid_rows;  // [1] int32 / int64, nullptr: no padding
  int gating_stride;
  int topk;
  int num_shared;
  int shared_base;
  float shared_weight;
  float routed_scaling_factor;
  bool valid_rows_i64;
};

template <bool kRenorm>
__global__ __launch_bounds__(kWave) void gate_append_kernel(const __grid_constant__ Params p) {
  const int token = blockIdx.x;
  const int lane = threadIdx.x;
  const bf16_t* row = p.gating + static_cast<int64_t>(token) * p.gating_stride;

  float vals[kEPT];
  float orig[kEPT];
  int idxs[kEPT];
#pragma unroll
  for (int i = 0; i < kEPT; ++i) {
    const int e = lane + i * kWave;
    const float score = score_sqrtsoftplus(static_cast<float>(row[e]));
    orig[i] = ::isnan(score) ? 0.0f : score;
    vals[i] = score;
    idxs[i] = e;
    vals[i] += static_cast<float>(p.bias[e]);
    vals[i] = fmaxf(vals[i], -INFINITY);
  }
  bool pad = false;
  if (p.num_valid_rows != nullptr) {
    const int64_t n = p.valid_rows_i64 ? *static_cast<const int64_t*>(p.num_valid_rows)
                                       : *static_cast<const int32_t*>(p.num_valid_rows);
    pad = token >= n;
  }

  sort6(vals, orig, idxs);

  int cursor = 0;
  float sum = 0.0f;
  int topk_index = 0;
  float topk_value = 0.0f;
  for (int k = 0; k < p.topk; ++k) {
    float my_val = cursor < kEPT ? vals[cursor] : -INFINITY;
    int my_idx = cursor < kEPT ? idxs[cursor] : 0;
    wave_argmax(my_val, my_idx);
    const bool won = cursor < kEPT && idxs[cursor] == my_idx;
    const float my_orig = won ? orig[cursor] : 0.0f;
    if (won) cursor++;
    const int win_lane = my_idx & (kWave - 1);
    const float weight =
        __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, my_orig), win_lane));
    if (lane == k) {
      topk_index = my_idx;
      topk_value = weight;
    }
    if constexpr (kRenorm) sum += weight;
  }
  if constexpr (kRenorm) {
    sum = p.routed_scaling_factor / fmaxf(sum, kRenormFloor);
  } else {
    sum = p.routed_scaling_factor;
  }

  const int width = p.topk + p.num_shared;
  float* w_row = p.weights + static_cast<int64_t>(token) * width;
  int32_t* id_row = p.ids + static_cast<int64_t>(token) * width;
  if (lane < p.topk) {
    w_row[lane] = pad ? 0.0f : topk_value * sum;
    id_row[lane] = pad ? 0 : topk_index;
  } else if (lane < width) {
    w_row[lane] = pad ? 0.0f : p.shared_weight;
    id_row[lane] = p.shared_base + lane - p.topk;
  }
}

}  // namespace dsv4_gate

struct Dsv4GateAppendKernel {
  static void run(
      const tvm::ffi::TensorView gating,
      const tvm::ffi::TensorView bias,
      const tvm::ffi::TensorView weights,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView num_valid_rows,  // [1] int32 / int64, or [0]: no padded rows
      const int64_t topk,
      const int64_t shared_base,
      const double shared_weight,
      const double routed_scaling_factor,
      const bool renorm) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto W = SymbolicSize{"width"};
    auto S = SymbolicSize{"gating_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({M, dsv4_gate::kExperts}).with_strides({S, 1}).with_dtype<bf16_t>().with_device(device_).verify(gating);
    TensorMatcher({dsv4_gate::kExperts}).with_dtype<bf16_t>().with_device(device_).verify(bias);
    TensorMatcher({M, W}).with_dtype<fp32_t>().with_device(device_).verify(weights);
    TensorMatcher({M, W}).with_dtype<int32_t>().with_device(device_).verify(ids);
    auto V = SymbolicSize{"num_valid_rows"};
    auto dt = SymbolicDType{};
    TensorMatcher({V}).with_dtype<int32_t, int64_t>(dt).with_device(device_).verify(num_valid_rows);
    const bool has_valid_rows = V.unwrap() > 0;
    const bool i64 = dt.is_type<int64_t>();
    const auto width = static_cast<int>(W.unwrap());
    RuntimeCheck(0 < topk && topk <= width && width <= dsv4_gate::kWave, "gate_append: topk ", topk, " width ", width);
    const auto num_tokens = static_cast<uint32_t>(M.unwrap());
    if (num_tokens == 0) return;
    const auto params = dsv4_gate::Params{
        .gating = static_cast<const bf16_t*>(gating.data_ptr()),
        .bias = static_cast<const bf16_t*>(bias.data_ptr()),
        .weights = static_cast<float*>(weights.data_ptr()),
        .ids = static_cast<int32_t*>(ids.data_ptr()),
        .num_valid_rows = has_valid_rows ? num_valid_rows.data_ptr() : nullptr,
        .gating_stride = static_cast<int>(S.unwrap()),
        .topk = static_cast<int>(topk),
        .num_shared = width - static_cast<int>(topk),
        .shared_base = static_cast<int>(shared_base),
        .shared_weight = static_cast<float>(shared_weight),
        .routed_scaling_factor = static_cast<float>(routed_scaling_factor),
        .valid_rows_i64 = i64,
    };
    const auto kernel = renorm ? dsv4_gate::gate_append_kernel<true> : dsv4_gate::gate_append_kernel<false>;
    LaunchKernel(num_tokens, dsv4_gate::kWave, device_.unwrap())(kernel, params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

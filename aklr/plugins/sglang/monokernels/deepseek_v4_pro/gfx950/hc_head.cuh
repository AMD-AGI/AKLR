/// \file hc_head_hip.cuh
/// \brief DeepSeek-V4 hc_head LM-head mixer: the op of mhc_head.py's Triton kernel,
///   rsqrt = 1 / sqrt(mean(x^2) + eps)   (or 1 / (sqrt(mean(x^2)) + eps))   over the flattened [hc, hidden] row
///   pre[m] = sigmoid(dot(fn[m], x) * rsqrt * scale + base[m]) + hc_eps
///   y[d]   = bf16(sum_m pre[m] * x[m, d])
/// with one 512-thread block per row instead of one 4-warp program: every lane streams 16-byte vectors of x and
/// fn, the five sums are reduced across the block, then the block writes the row. fp32 math throughout; the
/// summation order differs from Triton's, so y can differ from it in the last bf16 bit.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace hc_head {

constexpr int kThreads = 512;
constexpr int kWave = 64;
constexpr int kWaves = kThreads / kWave;
constexpr int kHc = 4;

struct Params {
  const bf16_t* __restrict__ x;   // [T, kHc, hidden]
  const float* __restrict__ fn;   // [kHc, kHc * hidden]
  const float* __restrict__ scale;  // [1]
  const float* __restrict__ base;   // [kHc]
  bf16_t* __restrict__ y;         // [T, hidden]
  int hidden;
  float norm_eps;
  float hc_eps;
  bool eps_outside_sqrt;
};

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ uint32_t f2bf(float f) {  // round to nearest even, as .to(bfloat16)
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7f800000u) == 0x7f800000u) return (u >> 16) | ((u & 0xffffu) ? 0x40u : 0u);  // inf / nan
  u += 0x7fffu + ((u >> 16) & 1u);
  return u >> 16;
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int s = kWave / 2; s > 0; s >>= 1) v += __shfl_xor(v, s, kWave);
  return v;
}

__global__ __launch_bounds__(kThreads) void hc_head_kernel(const __grid_constant__ Params p) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int64_t ktotal = static_cast<int64_t>(kHc) * p.hidden;
  const uint4* xv = reinterpret_cast<const uint4*>(p.x + row * ktotal);  // 8 bf16 a vector
  const int nvec = static_cast<int>(ktotal / 8);

  float sumsq = 0.0f, mix[kHc] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (int v = tid; v < nvec; v += kThreads) {
    const uint4 q = xv[v];
    float xs[8] = {bf_lo(q.x), bf_hi(q.x), bf_lo(q.y), bf_hi(q.y), bf_lo(q.z), bf_hi(q.z), bf_lo(q.w), bf_hi(q.w)};
#pragma unroll
    for (int j = 0; j < 8; ++j) sumsq += xs[j] * xs[j];
#pragma unroll
    for (int m = 0; m < kHc; ++m) {
      const float4* f = reinterpret_cast<const float4*>(p.fn + m * ktotal + static_cast<int64_t>(v) * 8);
      const float4 a = f[0], b = f[1];
      mix[m] += a.x * xs[0] + a.y * xs[1] + a.z * xs[2] + a.w * xs[3] + b.x * xs[4] + b.y * xs[5] + b.z * xs[6] +
                b.w * xs[7];
    }
  }

  __shared__ float s_red[kWaves][kHc + 1];
  __shared__ float s_pre[kHc];
  const int lane = tid % kWave, wave = tid / kWave;
  sumsq = wave_sum(sumsq);
#pragma unroll
  for (int m = 0; m < kHc; ++m) mix[m] = wave_sum(mix[m]);
  if (lane == 0) {
    s_red[wave][0] = sumsq;
#pragma unroll
    for (int m = 0; m < kHc; ++m) s_red[wave][m + 1] = mix[m];
  }
  __syncthreads();
  if (tid < kHc) {
    float ss = 0.0f, mx = 0.0f;
#pragma unroll
    for (int w = 0; w < kWaves; ++w) {
      ss += s_red[w][0];
      mx += s_red[w][tid + 1];
    }
    const float mean = ss / static_cast<float>(ktotal);
    const float rsqrt = p.eps_outside_sqrt ? 1.0f / (sqrtf(mean) + p.norm_eps) : 1.0f / sqrtf(mean + p.norm_eps);
    const float z = mx * rsqrt * p.scale[0] + p.base[tid];
    s_pre[tid] = 1.0f / (1.0f + expf(-z)) + p.hc_eps;
  }
  __syncthreads();
  const float pre0 = s_pre[0], pre1 = s_pre[1], pre2 = s_pre[2], pre3 = s_pre[3];

  const int dvec = p.hidden / 8;
  uint4* yv = reinterpret_cast<uint4*>(p.y + static_cast<int64_t>(row) * p.hidden);
  for (int v = tid; v < dvec; v += kThreads) {
    const uint4 a = xv[v], b = xv[dvec + v], c = xv[2 * dvec + v], d = xv[3 * dvec + v];
    const uint32_t aa[4] = {a.x, a.y, a.z, a.w}, bb[4] = {b.x, b.y, b.z, b.w}, cc[4] = {c.x, c.y, c.z, c.w},
                   dd[4] = {d.x, d.y, d.z, d.w};
    uint32_t out[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float lo = pre0 * bf_lo(aa[j]) + pre1 * bf_lo(bb[j]) + pre2 * bf_lo(cc[j]) + pre3 * bf_lo(dd[j]);
      const float hi = pre0 * bf_hi(aa[j]) + pre1 * bf_hi(bb[j]) + pre2 * bf_hi(cc[j]) + pre3 * bf_hi(dd[j]);
      out[j] = f2bf(lo) | (f2bf(hi) << 16);
    }
    yv[v] = uint4{out[0], out[1], out[2], out[3]};
  }
}

}  // namespace hc_head

struct HcHeadKernel {
  static void run(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView fn,
      const tvm::ffi::TensorView scale,
      const tvm::ffi::TensorView base,
      const tvm::ffi::TensorView y,
      const double norm_eps,
      const double hc_eps,
      const bool eps_outside_sqrt) {
    using namespace host;
    auto T = SymbolicSize{"T"};
    auto H = SymbolicSize{"hidden"};
    auto K = SymbolicSize{"hc_hidden"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({T, hc_head::kHc, H}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({hc_head::kHc, K}).with_dtype<fp32_t>().with_device(device_).verify(fn);
    TensorMatcher({1}).with_dtype<fp32_t>().with_device(device_).verify(scale);
    TensorMatcher({hc_head::kHc}).with_dtype<fp32_t>().with_device(device_).verify(base);
    TensorMatcher({T, H}).with_dtype<bf16_t>().with_device(device_).verify(y);
    const auto hidden = static_cast<int>(H.unwrap());
    RuntimeCheck(K.unwrap() == hc_head::kHc * hidden && hidden % 8 == 0, "hc_head: shapes");
    const auto rows = static_cast<uint32_t>(T.unwrap());
    if (rows == 0) return;
    const auto params = hc_head::Params{
        .x = static_cast<const bf16_t*>(x.data_ptr()),
        .fn = static_cast<const float*>(fn.data_ptr()),
        .scale = static_cast<const float*>(scale.data_ptr()),
        .base = static_cast<const float*>(base.data_ptr()),
        .y = static_cast<bf16_t*>(y.data_ptr()),
        .hidden = hidden,
        .norm_eps = static_cast<float>(norm_eps),
        .hc_eps = static_cast<float>(hc_eps),
        .eps_outside_sqrt = eps_outside_sqrt,
    };
    LaunchKernel(rows, hc_head::kThreads, device_.unwrap())(hc_head::hc_head_kernel, params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

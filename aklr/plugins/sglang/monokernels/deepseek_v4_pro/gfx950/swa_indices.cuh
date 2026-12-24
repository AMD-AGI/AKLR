/// \file swa_indices_hip.cuh
/// \brief The SWA part of make_core_attn_metadata, default window path: seq_lens_casual
/// as int32, positions = seq - 1, swa_page_indices[t, w] = full_to_swa[req_to_token[rpi[t], pos - w]] (or
/// full_to_swa[-1] where pos - w < 0, as indexing a masked -1 does), int32, and swa_topk_lengths = min(seq, window),
/// in one kernel instead of ~12 torch ops. Integer math, the same values.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace swa_indices {

constexpr int kWindow = 128;

struct Params {
  const void* seq_lens;        // [T] int32 / int64
  const void* rpi;             // [T] int32 / int64
  const int32_t* req_to_token; // [reqs, stride]
  const int64_t* full_to_swa;  // [n_full]
  int32_t* seq_i32;            // [T]
  int32_t* positions;          // [T]
  int32_t* swa_page_indices;   // [T, kWindow]
  int32_t* swa_lengths;        // [T]
  int64_t r2t_stride;
  int64_t n_full;
  int32_t T;
  bool seq_i64, rpi_i64;
};

__global__ __launch_bounds__(kWindow) void swa_indices_kernel(const __grid_constant__ Params p) {
  const int t = blockIdx.x;
  const int w = threadIdx.x;
  const int32_t seq = p.seq_i64 ? static_cast<int32_t>(static_cast<const int64_t*>(p.seq_lens)[t])
                                : static_cast<const int32_t*>(p.seq_lens)[t];
  const int64_t r = p.rpi_i64 ? static_cast<const int64_t*>(p.rpi)[t]
                              : static_cast<int64_t>(static_cast<const int32_t*>(p.rpi)[t]);
  const int32_t pos = seq - 1;
  if (w == 0) {
    p.seq_i32[t] = seq;
    p.positions[t] = pos;
    p.swa_lengths[t] = seq < kWindow ? seq : kWindow;
  }
  const int32_t off = pos - w;
  int64_t raw = -1;
  if (off >= 0) raw = p.req_to_token[r * p.r2t_stride + off];
  const int64_t swa = p.full_to_swa[raw >= 0 ? raw : p.n_full + raw];
  p.swa_page_indices[static_cast<int64_t>(t) * kWindow + w] = static_cast<int32_t>(swa);
}

}  // namespace swa_indices

struct SwaIndicesKernel {
  static void run(
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView rpi,
      const tvm::ffi::TensorView req_to_token,
      const tvm::ffi::TensorView full_to_swa,
      const tvm::ffi::TensorView seq_i32,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView swa_page_indices,
      const tvm::ffi::TensorView swa_lengths) {
    using namespace host;
    namespace si = swa_indices;
    auto T = SymbolicSize{"T"};
    auto S = SymbolicSize{"r2t_stride"};
    auto F = SymbolicSize{"n_full"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    auto seq_t = SymbolicDType{}, rpi_t = SymbolicDType{};
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(seq_t).with_device(device_).verify(seq_lens);
    TensorMatcher({T}).with_dtype<int32_t, int64_t>(rpi_t).with_device(device_).verify(rpi);
    TensorMatcher({-1, -1}).with_strides({S, 1}).with_dtype<int32_t>().with_device(device_).verify(req_to_token);
    TensorMatcher({F}).with_dtype<int64_t>().with_device(device_).verify(full_to_swa);
    TensorMatcher({T}).with_dtype<int32_t>().with_device(device_).verify(seq_i32).verify(positions).verify(swa_lengths);
    TensorMatcher({T, si::kWindow}).with_dtype<int32_t>().with_device(device_).verify(swa_page_indices);
    const auto n = static_cast<uint32_t>(T.unwrap());
    if (n == 0) return;
    const auto params = si::Params{
        .seq_lens = seq_lens.data_ptr(),
        .rpi = rpi.data_ptr(),
        .req_to_token = static_cast<const int32_t*>(req_to_token.data_ptr()),
        .full_to_swa = static_cast<const int64_t*>(full_to_swa.data_ptr()),
        .seq_i32 = static_cast<int32_t*>(seq_i32.data_ptr()),
        .positions = static_cast<int32_t*>(positions.data_ptr()),
        .swa_page_indices = static_cast<int32_t*>(swa_page_indices.data_ptr()),
        .swa_lengths = static_cast<int32_t*>(swa_lengths.data_ptr()),
        .r2t_stride = S.unwrap(),
        .n_full = F.unwrap(),
        .T = static_cast<int32_t>(n),
        .seq_i64 = seq_t.is_type<int64_t>(),
        .rpi_i64 = rpi_t.is_type<int64_t>(),
    };
    LaunchKernel(n, si::kWindow, device_.unwrap())(si::swa_indices_kernel, params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

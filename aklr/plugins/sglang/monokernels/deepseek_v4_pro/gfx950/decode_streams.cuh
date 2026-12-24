/// \file decode_streams_hip.cuh
/// \brief The unified-KV decode streams: runtime.build_decode_streams in one kernel
/// instead of ~14 (int32 copies, three cumsum + pad, two adds, an arange, the paged-decode-indices kernel and the
/// HCA fill_compress_tail). One block per token: it sums the lengths of the tokens before it (so no block waits on
/// another), writes its indptr entries, its SWA window prefix into the three streams and its HCA compressed tail.
/// Integer math, the same values as the ops it replaces.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace decode_streams {

constexpr int kThreads = 256;

struct Params {
  const void* state_slot;  // [N]
  const void* positions;   // [N]
  const int32_t* swa_len;  // [N]
  const int32_t* hca_len;  // [N]
  const int32_t* csa_len;  // [N]
  const int32_t* hca_pages;  // [N, hca_width], row stride hca_stride
  int64_t hca_stride;
  int32_t* swa_p;          // [N + 1]
  int32_t* hca_p;
  int32_t* csa_p;
  int32_t* swa_i;
  int32_t* hca_i;
  int32_t* csa_i;
  int32_t n;
  int32_t hca_width;
  int32_t hca_block;  // fill_compress_tail's BLOCK: min(1024, next_pow2(max(hca_width, 1)))
  int32_t win;
  int32_t ring_stride;
  int32_t swa_pages;
  bool slot_i64;
  bool pos_i64;
};

__device__ __forceinline__ int32_t ld32(const void* p, int i, bool i64) {
  return i64 ? static_cast<int32_t>(static_cast<const int64_t*>(p)[i]) : static_cast<const int32_t*>(p)[i];
}

__global__ __launch_bounds__(kThreads) void decode_streams_kernel(const __grid_constant__ Params p) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  // exclusive prefix (int32, as cumsum(dtype=int32)) of swa, swa + hca, swa + csa over the tokens before t
  int32_t s0 = 0, s1 = 0, s2 = 0;
  for (int u = tid; u < t; u += kThreads) {
    const int32_t a = p.swa_len[u];
    s0 += a;
    s1 += a + p.hca_len[u];
    s2 += a + p.csa_len[u];
  }
  __shared__ int32_t red[3][kThreads / 64];
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    s0 += __shfl_xor(s0, off, 64);
    s1 += __shfl_xor(s1, off, 64);
    s2 += __shfl_xor(s2, off, 64);
  }
  if (tid % 64 == 0) {
    red[0][tid / 64] = s0;
    red[1][tid / 64] = s1;
    red[2][tid / 64] = s2;
  }
  __syncthreads();
  int32_t b0 = 0, b1 = 0, b2 = 0;
#pragma unroll
  for (int w = 0; w < kThreads / 64; ++w) {
    b0 += red[0][w];
    b1 += red[1][w];
    b2 += red[2][w];
  }
  const int32_t swa = p.swa_len[t], hca = p.hca_len[t], csa = p.csa_len[t];
  if (tid == 0) {
    if (t == 0) p.swa_p[0] = p.hca_p[0] = p.csa_p[0] = 0;
    p.swa_p[t + 1] = b0 + swa;
    p.hca_p[t + 1] = b1 + swa + hca;
    p.csa_p[t + 1] = b2 + swa + csa;
  }
  // write_v4_paged_decode_indices: the SWA window prefix, n = min(pos + 1, win) slots, into all three streams
  const int32_t slot = ld32(p.state_slot, t, p.slot_i64);
  const int32_t pos = ld32(p.positions, t, p.pos_i64);
  const int32_t n = pos + 1 < p.win ? pos + 1 : p.win;
  for (int i = tid; i < n; i += kThreads) {
    const int32_t abs_pos = pos - n + 1 + i;
    const int32_t paged = slot * p.ring_stride + abs_pos % p.ring_stride;
    p.swa_i[b0 + i] = paged;
    p.csa_i[b2 + i] = paged;
    p.hca_i[b1 + i] = paged;
  }
  // fill_compress_tail of the HCA stream: hca[t] compressed slots after the SWA prefix
  if (p.hca_width > 0) {
    const int32_t cbase = b1 + swa;
    const int32_t jmax = (p.hca_width + p.hca_block - 1) / p.hca_block * p.hca_block;
    const int32_t* pages = p.hca_pages + static_cast<int64_t>(t) * p.hca_stride;
    for (int j = tid; j < jmax; j += kThreads) {
      if (j < hca) {
        const int32_t pi = pages[j < p.hca_width - 1 ? j : p.hca_width - 1];
        p.hca_i[cbase + j] = pi >= 0 ? pi + p.swa_pages : -1;
      }
    }
  }
}

}  // namespace decode_streams

struct DecodeStreamsKernel {
  static void run(
      const tvm::ffi::TensorView state_slot,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView swa_len,
      const tvm::ffi::TensorView hca_len,
      const tvm::ffi::TensorView csa_len,
      const tvm::ffi::TensorView hca_pages,
      const tvm::ffi::TensorView swa_p,
      const tvm::ffi::TensorView hca_p,
      const tvm::ffi::TensorView csa_p,
      const tvm::ffi::TensorView swa_i,
      const tvm::ffi::TensorView hca_i,
      const tvm::ffi::TensorView csa_i,
      const int64_t win,
      const int64_t ring_stride,
      const int64_t swa_pages) {
    using namespace host;
    auto N = SymbolicSize{"N"};
    auto N1 = SymbolicSize{"N1"};
    auto W = SymbolicSize{"hca_width"};
    auto PS = SymbolicSize{"hca_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    auto slot_t = SymbolicDType{}, pos_t = SymbolicDType{};
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(slot_t).with_device(device_).verify(state_slot);
    TensorMatcher({N}).with_dtype<int32_t, int64_t>(pos_t).with_device(device_).verify(positions);
    TensorMatcher({N}).with_dtype<int32_t>().with_device(device_).verify(swa_len).verify(hca_len).verify(csa_len);
    TensorMatcher({N, W}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device_).verify(hca_pages);
    TensorMatcher({N1}).with_dtype<int32_t>().with_device(device_).verify(swa_p).verify(hca_p).verify(csa_p);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(swa_i);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(hca_i);
    TensorMatcher({-1}).with_dtype<int32_t>().with_device(device_).verify(csa_i);
    const auto n = static_cast<int32_t>(N.unwrap());
    RuntimeCheck(N1.unwrap() == n + 1, "decode streams: indptr length");
    if (n == 0) return;
    const auto width = static_cast<int32_t>(W.unwrap());
    int32_t block = 1;
    while (block < (width > 1 ? width : 1)) block <<= 1;
    block = block < 1024 ? block : 1024;
    const auto params = decode_streams::Params{
        .state_slot = state_slot.data_ptr(),
        .positions = positions.data_ptr(),
        .swa_len = static_cast<const int32_t*>(swa_len.data_ptr()),
        .hca_len = static_cast<const int32_t*>(hca_len.data_ptr()),
        .csa_len = static_cast<const int32_t*>(csa_len.data_ptr()),
        .hca_pages = static_cast<const int32_t*>(hca_pages.data_ptr()),
        .hca_stride = PS.unwrap(),
        .swa_p = static_cast<int32_t*>(swa_p.data_ptr()),
        .hca_p = static_cast<int32_t*>(hca_p.data_ptr()),
        .csa_p = static_cast<int32_t*>(csa_p.data_ptr()),
        .swa_i = static_cast<int32_t*>(swa_i.data_ptr()),
        .hca_i = static_cast<int32_t*>(hca_i.data_ptr()),
        .csa_i = static_cast<int32_t*>(csa_i.data_ptr()),
        .n = n,
        .hca_width = width,
        .hca_block = block,
        .win = static_cast<int32_t>(win),
        .ring_stride = static_cast<int32_t>(ring_stride),
        .swa_pages = static_cast<int32_t>(swa_pages),
        .slot_i64 = slot_t.is_type<int64_t>(),
        .pos_i64 = pos_t.is_type<int64_t>(),
    };
    LaunchKernel(static_cast<uint32_t>(n), decode_streams::kThreads, device_.unwrap())(
        decode_streams::decode_streams_kernel, params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

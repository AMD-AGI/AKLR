/// \file prefill_meta_hip.cuh
/// \brief The unified-KV per-token prefill metadata: what
/// _attach_unified_kv_prefill_meta builds with repeat_interleave, cumsum, four gathers and pads (~14 kernels), in
/// one: for token t of request b (b from the extend lengths): state_slot = req_pool_indices[b], chunk_start =
/// seq_len[b] - extend[b], cu_q = sum(extend[:b]), final_pos = seq_len[b] - 1; padding rows (t >= num_tokens) take
/// req_pool_indices_repeated[t], 0, 0 and the SWA window. Integer math, the same values.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace prefill_meta {

struct Params {
  const void* req_pool_indices;  // [bs]
  const void* req_pool_repeated;  // [>= padded]
  const void* seq_lens;          // [bs]
  const void* extend_lens;       // [bs]
  void* state_slot;              // [padded], req_pool_indices' dtype
  int64_t* chunk_start;          // [padded]
  int64_t* cu_q;
  int64_t* final_pos;
  int32_t bs;
  int32_t num_tokens;
  int32_t padded;
  int64_t win;
  bool rpi_i64, rep_i64, seq_i64, ext_i64;
};

__device__ __forceinline__ int64_t ld(const void* p, int i, bool i64) {
  return i64 ? static_cast<const int64_t*>(p)[i] : static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);
}

__global__ __launch_bounds__(256) void prefill_meta_kernel(const __grid_constant__ Params p) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= p.padded) return;
  int64_t slot, cstart = 0, cq = 0, fpos = p.win;
  if (t < p.num_tokens) {
    int64_t cum = 0;
    int b = 0;
    for (; b < p.bs; ++b) {
      const int64_t e = ld(p.extend_lens, b, p.ext_i64);
      if (t < cum + e) break;
      cum += e;
    }
    if (b >= p.bs) b = p.bs - 1;  // unreachable when num_tokens == sum(extend)
    const int64_t seq = ld(p.seq_lens, b, p.seq_i64);
    slot = ld(p.req_pool_indices, b, p.rpi_i64);
    cstart = seq - ld(p.extend_lens, b, p.ext_i64);
    cq = cum;
    fpos = seq - 1;
  } else {
    slot = ld(p.req_pool_repeated, t, p.rep_i64);
  }
  if (p.rpi_i64) {
    static_cast<int64_t*>(p.state_slot)[t] = slot;
  } else {
    static_cast<int32_t*>(p.state_slot)[t] = static_cast<int32_t>(slot);
  }
  p.chunk_start[t] = cstart;
  p.cu_q[t] = cq;
  p.final_pos[t] = fpos;
}

}  // namespace prefill_meta

struct PrefillMetaKernel {
  static void run(
      const tvm::ffi::TensorView req_pool_indices,
      const tvm::ffi::TensorView req_pool_repeated,
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView extend_lens,
      const tvm::ffi::TensorView state_slot,
      const tvm::ffi::TensorView chunk_start,
      const tvm::ffi::TensorView cu_q,
      const tvm::ffi::TensorView final_pos,
      const int64_t num_tokens,
      const int64_t win) {
    using namespace host;
    auto B = SymbolicSize{"bs"};
    auto P = SymbolicSize{"padded"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    auto rpi_t = SymbolicDType{}, rep_t = SymbolicDType{}, seq_t = SymbolicDType{}, ext_t = SymbolicDType{};
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(rpi_t).with_device(device_).verify(req_pool_indices);
    TensorMatcher({-1}).with_dtype<int32_t, int64_t>(rep_t).with_device(device_).verify(req_pool_repeated);
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(seq_t).with_device(device_).verify(seq_lens);
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(ext_t).with_device(device_).verify(extend_lens);
    TensorMatcher({P}).with_device(device_).verify(state_slot);
    TensorMatcher({P}).with_dtype<int64_t>().with_device(device_).verify(chunk_start).verify(cu_q).verify(final_pos);
    const auto padded = static_cast<int32_t>(P.unwrap());
    RuntimeCheck(num_tokens <= padded, "prefill meta: num_tokens > padded");
    RuntimeCheck(req_pool_repeated.size(0) >= padded || num_tokens == padded, "prefill meta: repeated too short");
    RuntimeCheck(state_slot.dtype() == req_pool_indices.dtype(), "prefill meta: state_slot dtype");
    if (padded == 0) return;
    const auto params = prefill_meta::Params{
        .req_pool_indices = req_pool_indices.data_ptr(),
        .req_pool_repeated = req_pool_repeated.data_ptr(),
        .seq_lens = seq_lens.data_ptr(),
        .extend_lens = extend_lens.data_ptr(),
        .state_slot = state_slot.data_ptr(),
        .chunk_start = static_cast<int64_t*>(chunk_start.data_ptr()),
        .cu_q = static_cast<int64_t*>(cu_q.data_ptr()),
        .final_pos = static_cast<int64_t*>(final_pos.data_ptr()),
        .bs = static_cast<int32_t>(B.unwrap()),
        .num_tokens = static_cast<int32_t>(num_tokens),
        .padded = padded,
        .win = win,
        .rpi_i64 = rpi_t.is_type<int64_t>(),
        .rep_i64 = rep_t.is_type<int64_t>(),
        .seq_i64 = seq_t.is_type<int64_t>(),
        .ext_i64 = ext_t.is_type<int64_t>(),
    };
    LaunchKernel((padded + 255) / 256, 256, device_.unwrap())(prefill_meta::prefill_meta_kernel, params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

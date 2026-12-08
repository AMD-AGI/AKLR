/// \file fp4_kwrite_meta_hip.cuh
/// \brief The FP4 indexer K-write metadata: fp4_indexer_hip.prepare_fp4_k_write_metadata's
/// RoPE positions and cache slots of a compressor plan in one kernel instead of ~20 torch elementwise ops:
///   seq = plan[r].seq_len; pos = seq - ratio; valid = 0 <= pos < rope_len; pos = valid ? pos : 0
///   valid &= seq % ratio == 0
///   decode plan: slot = out_loc[r]; prefill plan: rid = plan[r].ragged_id & 0xffff, valid &= rid < n_out,
///   slot = out_loc[min(rid, n_out - 1)] (n_out == 0: invalid); slot = valid ? slot : -1
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace kwrite_meta {

struct Params {
  const int32_t* plan;  // [rows, plan_words] int32 view of the plan
  const int64_t* out_loc;
  int64_t* positions;
  int64_t* slots;
  int32_t rows;
  int32_t plan_words;
  int32_t n_out;
  int32_t ratio;
  int64_t rope_len;
  bool decode;
};

__global__ __launch_bounds__(256) void kwrite_meta_kernel(const __grid_constant__ Params p) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= p.rows) return;
  const int64_t seq = p.plan[static_cast<int64_t>(r) * p.plan_words];
  int64_t pos = seq - p.ratio;
  bool valid = pos >= 0 && pos < p.rope_len;
  if (!valid) pos = 0;
  valid = valid && (seq % p.ratio) == 0;
  int64_t slot;
  if (p.decode) {
    slot = p.out_loc[r];
  } else if (p.n_out == 0) {
    slot = -1;
    valid = false;
  } else {
    const int64_t rid = p.plan[static_cast<int64_t>(r) * p.plan_words + 1] & 0xffff;
    valid = valid && rid < p.n_out;
    slot = p.out_loc[rid < p.n_out - 1 ? rid : p.n_out - 1];
  }
  p.positions[r] = pos;
  p.slots[r] = valid ? slot : -1;
}

}  // namespace kwrite_meta

struct Fp4KWriteMetaKernel {
  static void run(
      const tvm::ffi::TensorView plan_words,  // [rows, words] int32
      const tvm::ffi::TensorView out_loc,     // [n_out] int64
      const tvm::ffi::TensorView positions,   // [rows] int64
      const tvm::ffi::TensorView slots,       // [rows] int64
      const int64_t ratio,
      const int64_t rope_len,
      const bool decode) {
    using namespace host;
    auto R = SymbolicSize{"rows"};
    auto Wd = SymbolicSize{"words"};
    auto N = SymbolicSize{"n_out"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({R, Wd}).with_dtype<int32_t>().with_device(device_).verify(plan_words);
    TensorMatcher({N}).with_dtype<int64_t>().with_device(device_).verify(out_loc);
    TensorMatcher({R}).with_dtype<int64_t>().with_device(device_).verify(positions).verify(slots);
    const auto rows = static_cast<int32_t>(R.unwrap());
    if (decode) RuntimeCheck(N.unwrap() >= rows, "kwrite meta: decode out_loc shorter than the plan");
    if (rows == 0) return;
    const auto params = kwrite_meta::Params{
        .plan = static_cast<const int32_t*>(plan_words.data_ptr()),
        .out_loc = static_cast<const int64_t*>(out_loc.data_ptr()),
        .positions = static_cast<int64_t*>(positions.data_ptr()),
        .slots = static_cast<int64_t*>(slots.data_ptr()),
        .rows = rows,
        .plan_words = static_cast<int32_t>(Wd.unwrap()),
        .n_out = static_cast<int32_t>(N.unwrap()),
        .ratio = static_cast<int32_t>(ratio),
        .rope_len = rope_len,
        .decode = decode,
    };
    LaunchKernel((rows + 255) / 256, 256, device_.unwrap())(kwrite_meta::kwrite_meta_kernel, params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

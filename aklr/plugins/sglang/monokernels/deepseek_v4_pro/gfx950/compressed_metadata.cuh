/// \file compressed_metadata_hip.cuh
/// \brief DeepSeek-V4 compressed-attention metadata: what metadata_kernel.py's
/// _init_compressed_attn_metadata_kernel writes, with the C128 page-index rows split over grid.y (1024 entries a
/// block) instead of one program looping over the whole page-table width per row. Integer math, same results.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {
inline namespace aklr_v4pro {

namespace compressed_metadata {

constexpr int kThreads = 256;
constexpr int kPerThread = 4;
constexpr int kChunk = kThreads * kPerThread;

struct Params {
  const void* seq_lens;
  const void* positions;
  const void* raw_out_loc;
  const int32_t* page_table;  // [bs, max_pages]
  int64_t* c4_out_loc;
  int32_t* c4_positions;
  int32_t* c4_seq_lens_raw;
  int32_t* c4_seq_lens_clamp1;
  int64_t* c128_out_loc;
  int32_t* c128_positions;
  int32_t* c128_seq_lens_raw;
  int32_t* c128_seq_lens_clamp1;
  int32_t* c128_page_indices;  // [bs, cur_max_seq_len] or nullptr
  int64_t page_table_stride;
  int32_t bs;
  int32_t num_write_tokens;
  int32_t max_pages;
  int32_t cur_max_seq_len;
  int32_t c128_page_size;
};

template <typename T>
__device__ __forceinline__ int64_t ld(const void* p, int i) {
  return static_cast<int64_t>(static_cast<const T*>(p)[i]);
}

template <typename SeqT, typename PosT, typename LocT>
__global__ __launch_bounds__(kThreads) void metadata_kernel(const __grid_constant__ Params p) {
  const int b = blockIdx.x;
  if (b >= p.bs) return;
  const int64_t seq_len = ld<SeqT>(p.seq_lens, b);
  const int64_t c128_raw = seq_len / 128;
  if (blockIdx.y == 0 && threadIdx.x == 0) {
    const int64_t position = ld<PosT>(p.positions, b);
    const bool write = b < p.num_write_tokens;
    const int64_t raw_out_loc = write ? ld<LocT>(p.raw_out_loc, b) : 0;
    const int64_t c4_raw = seq_len / 4;
    if (write) p.c4_out_loc[b] = (seq_len % 4) == 0 ? raw_out_loc / 4 : 0;
    p.c4_positions[b] = static_cast<int32_t>(position & ~int64_t{3});
    p.c4_seq_lens_raw[b] = static_cast<int32_t>(c4_raw);
    p.c4_seq_lens_clamp1[b] = static_cast<int32_t>(c4_raw > 1 ? c4_raw : 1);
    if (write) p.c128_out_loc[b] = (seq_len % 128) == 0 ? raw_out_loc / 128 : 0;
    p.c128_positions[b] = static_cast<int32_t>(position & ~int64_t{127});
    p.c128_seq_lens_raw[b] = static_cast<int32_t>(c128_raw);
    p.c128_seq_lens_clamp1[b] = static_cast<int32_t>(c128_raw > 1 ? c128_raw : 1);
  }
  if (p.c128_page_indices == nullptr) return;
  const int32_t* table = p.page_table + b * p.page_table_stride;
  int32_t* out = p.c128_page_indices + static_cast<int64_t>(b) * p.cur_max_seq_len;
#pragma unroll
  for (int i = 0; i < kPerThread; ++i) {
    const int off = blockIdx.y * kChunk + i * kThreads + threadIdx.x;
    if (off >= p.cur_max_seq_len) break;
    const int page_idx = off / p.c128_page_size;
    const int in_page = off % p.c128_page_size;
    const int32_t page = page_idx < p.max_pages ? table[page_idx] : 0;
    const int32_t val = page * p.c128_page_size + in_page;
    out[off] = off < c128_raw ? val : -1;
  }
}

}  // namespace compressed_metadata

struct CompressedMetadataKernel {
  static void run(
      const tvm::ffi::TensorView seq_lens,
      const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView raw_out_loc,
      const tvm::ffi::TensorView page_table,
      const tvm::ffi::TensorView c4_out_loc,
      const tvm::ffi::TensorView c4_positions,
      const tvm::ffi::TensorView c4_seq_lens_raw,
      const tvm::ffi::TensorView c4_seq_lens_clamp1,
      const tvm::ffi::TensorView c128_out_loc,
      const tvm::ffi::TensorView c128_positions,
      const tvm::ffi::TensorView c128_seq_lens_raw,
      const tvm::ffi::TensorView c128_seq_lens_clamp1,
      const tvm::ffi::TensorView c128_page_indices,  // [bs, L] int32, or [0] for none
      const int64_t c128_page_size) {
    using namespace host;
    namespace cm = compressed_metadata;
    auto B = SymbolicSize{"bs"};
    auto W = SymbolicSize{"num_write_tokens"};
    auto P = SymbolicSize{"max_pages"};
    auto PS = SymbolicSize{"page_table_stride"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    auto seq_t = SymbolicDType{}, pos_t = SymbolicDType{}, loc_t = SymbolicDType{};
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(seq_t).with_device(device_).verify(seq_lens);
    TensorMatcher({B}).with_dtype<int32_t, int64_t>(pos_t).with_device(device_).verify(positions);
    TensorMatcher({W}).with_dtype<int32_t, int64_t>(loc_t).with_device(device_).verify(raw_out_loc);
    TensorMatcher({W}).with_dtype<int64_t>().with_device(device_).verify(c4_out_loc).verify(c128_out_loc);
    TensorMatcher({B})
        .with_dtype<int32_t>()
        .with_device(device_)
        .verify(c4_positions)
        .verify(c4_seq_lens_raw)
        .verify(c4_seq_lens_clamp1)
        .verify(c128_positions)
        .verify(c128_seq_lens_raw)
        .verify(c128_seq_lens_clamp1);
    const bool pages = c128_page_indices.ndim() == 2;
    int32_t cur_max = 0, max_pages = 0;
    int64_t stride = 0;
    if (pages) {
      TensorMatcher({B, P}).with_strides({PS, 1}).with_dtype<int32_t>().with_device(device_).verify(page_table);
      auto L = SymbolicSize{"cur_max_seq_len"};
      TensorMatcher({B, L}).with_dtype<int32_t>().with_device(device_).verify(c128_page_indices);
      cur_max = static_cast<int32_t>(L.unwrap());
      max_pages = static_cast<int32_t>(P.unwrap());
      stride = PS.unwrap();
      RuntimeCheck(cur_max == c128_page_size * max_pages, "metadata: c128 page-index width");
    }
    const auto bs = static_cast<uint32_t>(B.unwrap());
    if (bs == 0) return;
    const auto params = cm::Params{
        .seq_lens = seq_lens.data_ptr(),
        .positions = positions.data_ptr(),
        .raw_out_loc = raw_out_loc.data_ptr(),
        .page_table = pages ? static_cast<const int32_t*>(page_table.data_ptr()) : nullptr,
        .c4_out_loc = static_cast<int64_t*>(c4_out_loc.data_ptr()),
        .c4_positions = static_cast<int32_t*>(c4_positions.data_ptr()),
        .c4_seq_lens_raw = static_cast<int32_t*>(c4_seq_lens_raw.data_ptr()),
        .c4_seq_lens_clamp1 = static_cast<int32_t*>(c4_seq_lens_clamp1.data_ptr()),
        .c128_out_loc = static_cast<int64_t*>(c128_out_loc.data_ptr()),
        .c128_positions = static_cast<int32_t*>(c128_positions.data_ptr()),
        .c128_seq_lens_raw = static_cast<int32_t*>(c128_seq_lens_raw.data_ptr()),
        .c128_seq_lens_clamp1 = static_cast<int32_t*>(c128_seq_lens_clamp1.data_ptr()),
        .c128_page_indices = pages ? static_cast<int32_t*>(c128_page_indices.data_ptr()) : nullptr,
        .page_table_stride = stride,
        .bs = static_cast<int32_t>(bs),
        .num_write_tokens = static_cast<int32_t>(W.unwrap()),
        .max_pages = max_pages,
        .cur_max_seq_len = cur_max,
        .c128_page_size = static_cast<int32_t>(c128_page_size),
    };
    const dim3 grid(bs, pages ? (cur_max + cm::kChunk - 1) / cm::kChunk : 1);
    const auto i64 = [](SymbolicDType& t) { return t.is_type<int64_t>(); };
    using KernelPtr = void (*)(const cm::Params);
    KernelPtr kernels[8] = {
        cm::metadata_kernel<int32_t, int32_t, int32_t>, cm::metadata_kernel<int32_t, int32_t, int64_t>,
        cm::metadata_kernel<int32_t, int64_t, int32_t>, cm::metadata_kernel<int32_t, int64_t, int64_t>,
        cm::metadata_kernel<int64_t, int32_t, int32_t>, cm::metadata_kernel<int64_t, int32_t, int64_t>,
        cm::metadata_kernel<int64_t, int64_t, int32_t>, cm::metadata_kernel<int64_t, int64_t, int64_t>,
    };
    const int which = (i64(seq_t) ? 4 : 0) + (i64(pos_t) ? 2 : 0) + (i64(loc_t) ? 1 : 0);
    LaunchKernel(grid, cm::kThreads, device_.unwrap())(kernels[which], params);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

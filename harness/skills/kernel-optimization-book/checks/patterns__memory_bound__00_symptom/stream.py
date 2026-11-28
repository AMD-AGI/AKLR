"""HIP stream microbenchmarks for the memory_bound Symptom checks: a read-only grid-stride stream (ordinary or
non-temporal 16 B loads), a 1:1 copy (ordinary or non-temporal stores), and a read-only kernel over a list of
whole experts in an expert pool (ordinary or non-temporal loads). Built with torch's load_inline (hipcc)."""
import os

CPP = r"""
#include <torch/extension.h>
void read_stream(torch::Tensor src, torch::Tensor sink, int64_t nt, int64_t blocks);
void copy_stream(torch::Tensor src, torch::Tensor dst, int64_t nt, int64_t blocks);
void read_experts(torch::Tensor pool, torch::Tensor eids, int64_t expert_bytes, torch::Tensor sink, int64_t nt, int64_t blocks);
void read_experts2(torch::Tensor pool, torch::Tensor eids, int64_t expert_bytes, torch::Tensor sink, int64_t nt, int64_t blocks);
"""

HIP = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));

template <bool NT> __device__ __forceinline__ u32x4 ld(const u32x4* p) {
  if constexpr (NT) return __builtin_nontemporal_load(p); else return *p;
}

template <bool NT>
__global__ void __launch_bounds__(256) k_read(const u32x4* __restrict__ src, size_t n, unsigned* sink) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  u32x4 acc = {0, 0, 0, 0};
  for (; i + 3 * stride < n; i += 4 * stride) {
    u32x4 a = ld<NT>(src + i), b = ld<NT>(src + i + stride), c = ld<NT>(src + i + 2 * stride), d = ld<NT>(src + i + 3 * stride);
    acc ^= a ^ b ^ c ^ d;
  }
  for (; i < n; i += stride) acc ^= ld<NT>(src + i);
  unsigned r = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (r == 0x9e3779b9u) sink[0] = r;   // never true for the data the checks use: keeps the loads live
}

template <bool NT>
__global__ void __launch_bounds__(256) k_copy(const u32x4* __restrict__ src, u32x4* __restrict__ dst, size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) {
    u32x4 a = src[i], b = src[i + stride], c = src[i + 2 * stride], d = src[i + 3 * stride];
    if constexpr (NT) {
      __builtin_nontemporal_store(a, dst + i); __builtin_nontemporal_store(b, dst + i + stride);
      __builtin_nontemporal_store(c, dst + i + 2 * stride); __builtin_nontemporal_store(d, dst + i + 3 * stride);
    } else { dst[i] = a; dst[i + stride] = b; dst[i + 2 * stride] = c; dst[i + 3 * stride] = d; }
  }
  for (; i < n; i += stride) { if constexpr (NT) __builtin_nontemporal_store(src[i], dst + i); else dst[i] = src[i]; }
}

// flattened over (touched expert, 16 B chunk of that expert's contiguous bytes)
template <bool NT>
__global__ void __launch_bounds__(256) k_experts(const u32x4* __restrict__ pool, const long* __restrict__ eids,
                                                 size_t per, size_t n, unsigned* sink) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  u32x4 acc = {0, 0, 0, 0};
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    size_t e = i / per, off = i - e * per;
    acc ^= ld<NT>(pool + (size_t)eids[e] * per + off);
  }
  unsigned r = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (r == 0x9e3779b9u) sink[0] = r;
}

// expert-major grid: blockIdx.y is the touched expert, blocks in x stride over its bytes, 4 loads in flight
template <bool NT>
__global__ void __launch_bounds__(256) k_experts2(const u32x4* __restrict__ pool, const long* __restrict__ eids,
                                                  size_t n, unsigned* sink) {
  const u32x4* src = pool + (size_t)eids[blockIdx.y] * n;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  u32x4 acc = {0, 0, 0, 0};
  for (; i + 3 * stride < n; i += 4 * stride) {
    u32x4 a = ld<NT>(src + i), b = ld<NT>(src + i + stride), c = ld<NT>(src + i + 2 * stride), d = ld<NT>(src + i + 3 * stride);
    acc ^= a ^ b ^ c ^ d;
  }
  for (; i < n; i += stride) acc ^= ld<NT>(src + i);
  unsigned r = acc.x ^ acc.y ^ acc.z ^ acc.w;
  if (r == 0x9e3779b9u) sink[0] = r;
}

void read_experts2(torch::Tensor pool, torch::Tensor eids, int64_t expert_bytes, torch::Tensor sink, int64_t nt, int64_t blocks) {
  size_t per = expert_bytes / 16;
  int64_t ne = eids.numel();
  dim3 grid((unsigned)std::max<int64_t>(1, (blocks + ne - 1) / ne), (unsigned)ne);
  auto s = at::hip::getCurrentHIPStream();
  if (nt) hipLaunchKernelGGL(k_experts2<true>, grid, dim3(256), 0, s, (const u32x4*)pool.data_ptr(), (const long*)eids.data_ptr(), per, (unsigned*)sink.data_ptr());
  else hipLaunchKernelGGL(k_experts2<false>, grid, dim3(256), 0, s, (const u32x4*)pool.data_ptr(), (const long*)eids.data_ptr(), per, (unsigned*)sink.data_ptr());
}

void read_stream(torch::Tensor src, torch::Tensor sink, int64_t nt, int64_t blocks) {
  size_t n = src.numel() * src.element_size() / 16;
  auto s = at::hip::getCurrentHIPStream();
  if (nt) hipLaunchKernelGGL(k_read<true>, dim3(blocks), dim3(256), 0, s, (const u32x4*)src.data_ptr(), n, (unsigned*)sink.data_ptr());
  else hipLaunchKernelGGL(k_read<false>, dim3(blocks), dim3(256), 0, s, (const u32x4*)src.data_ptr(), n, (unsigned*)sink.data_ptr());
}
void copy_stream(torch::Tensor src, torch::Tensor dst, int64_t nt, int64_t blocks) {
  size_t n = src.numel() * src.element_size() / 16;
  auto s = at::hip::getCurrentHIPStream();
  if (nt) hipLaunchKernelGGL(k_copy<true>, dim3(blocks), dim3(256), 0, s, (const u32x4*)src.data_ptr(), (u32x4*)dst.data_ptr(), n);
  else hipLaunchKernelGGL(k_copy<false>, dim3(blocks), dim3(256), 0, s, (const u32x4*)src.data_ptr(), (u32x4*)dst.data_ptr(), n);
}
void read_experts(torch::Tensor pool, torch::Tensor eids, int64_t expert_bytes, torch::Tensor sink, int64_t nt, int64_t blocks) {
  size_t per = expert_bytes / 16, n = per * eids.numel();
  auto s = at::hip::getCurrentHIPStream();
  if (nt) hipLaunchKernelGGL(k_experts<true>, dim3(blocks), dim3(256), 0, s, (const u32x4*)pool.data_ptr(), (const long*)eids.data_ptr(), per, n, (unsigned*)sink.data_ptr());
  else hipLaunchKernelGGL(k_experts<false>, dim3(blocks), dim3(256), 0, s, (const u32x4*)pool.data_ptr(), (const long*)eids.data_ptr(), per, n, (unsigned*)sink.data_ptr());
}
"""


def build():
    from torch.utils.cpp_extension import load_inline
    return load_inline(name="kbcheck_mb_stream_v2", cpp_sources=CPP, cuda_sources=HIP,
                       functions=["read_stream", "copy_stream", "read_experts", "read_experts2"],
                       extra_cuda_cflags=["-O3", "--offload-arch=gfx950"], verbose=False)

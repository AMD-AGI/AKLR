"""bf16 copy and transpose arms, with and without LDS staging (HIP, built with torch's load_inline).
copy:  direct  - 16-byte load, 16-byte store, same layout
       lds     - 16-byte load into LDS, barrier, 16-byte read of another thread's slot, 16-byte store
transpose (in R x C row-major, out C x R):
       t_2b    - 16-byte loads along a row, 8 per-element 2-byte stores down the output columns
       t_lds   - 64x64 tile through LDS, XOR-swizzled 16-byte slots; 16-byte loads and 16-byte stores
       t_reg   - each thread an 8x8 block: eight 16-byte loads, transpose in registers, eight 16-byte stores"""
import torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <hip/hip_runtime.h>
#include <torch/extension.h>
typedef unsigned short u16;
struct __align__(16) v8 { u16 e[8]; };

__global__ __launch_bounds__(256) void copy_direct(const uint4* __restrict__ a, uint4* __restrict__ b) {
  size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
  b[i] = a[i];
}
__global__ __launch_bounds__(256) void copy_lds(const uint4* __restrict__ a, uint4* __restrict__ b) {
  __shared__ uint4 buf[256];
  size_t base = (size_t)blockIdx.x * 256;
  buf[threadIdx.x] = a[base + threadIdx.x];
  __syncthreads();
  int j = threadIdx.x ^ 1;
  b[base + j] = buf[j];
}
// tile 64x64, block 256: thread t covers rows t/8 and t/8+32, vec t%8
__global__ __launch_bounds__(256) void t_2b(const v8* __restrict__ a, u16* __restrict__ b, int R, int C) {
  int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64, t = threadIdx.x;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r = r0 + t / 8 + 32 * i, c = c0 + 8 * (t % 8);
    v8 x = a[((size_t)r * C + c) / 8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) b[(size_t)(c + j) * R + r] = x.e[j];
  }
}
__global__ __launch_bounds__(256) void t_lds(const v8* __restrict__ a, v8* __restrict__ b, int R, int C) {
  __shared__ v8 tile[64][8];   // row r, 16-byte slot (vec ^ (r & 7))
  int r0 = blockIdx.y * 64, c0 = blockIdx.x * 64, t = threadIdx.x;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int r = t / 8 + 32 * i, v = t % 8;
    tile[r][v ^ (r & 7)] = a[((size_t)(r0 + r) * C + c0) / 8 + v];
  }
  __syncthreads();
  const u16* s = (const u16*)tile;
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    int oc = t / 8 + 32 * i, ov = t % 8;   // output row c0+oc, output vec ov = input rows 8ov..8ov+7
    v8 y;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      int r = 8 * ov + k;
      y.e[k] = s[r * 64 + (((oc / 8) ^ (r & 7)) * 8) + (oc % 8)];
    }
    b[((size_t)(c0 + oc) * R + r0) / 8 + ov] = y;
  }
}
// tile 128x128, block 256: thread t an 8x8 block at block-row t/16, block-col t%16
__global__ __launch_bounds__(256) void t_reg(const v8* __restrict__ a, v8* __restrict__ b, int R, int C) {
  int t = threadIdx.x;
  int r = blockIdx.y * 128 + 8 * (t / 16), c = blockIdx.x * 128 + 8 * (t % 16);
  v8 x[8], y[8];
  #pragma unroll
  for (int k = 0; k < 8; ++k) x[k] = a[((size_t)(r + k) * C + c) / 8];
  #pragma unroll
  for (int j = 0; j < 8; ++j)
    #pragma unroll
    for (int k = 0; k < 8; ++k) y[j].e[k] = x[k].e[j];
  #pragma unroll
  for (int j = 0; j < 8; ++j) b[((size_t)(c + j) * R + r) / 8] = y[j];
}

void launch(int which, torch::Tensor a, torch::Tensor b) {
  hipStream_t s = at::cuda::getCurrentCUDAStream();
  int R = a.size(0), C = a.size(1);
  size_t n16 = (size_t)R * C / 8;
  switch (which) {
  case 0: hipLaunchKernelGGL(copy_direct, dim3(n16 / 256), dim3(256), 0, s, (const uint4*)a.data_ptr(), (uint4*)b.data_ptr()); break;
  case 1: hipLaunchKernelGGL(copy_lds, dim3(n16 / 256), dim3(256), 0, s, (const uint4*)a.data_ptr(), (uint4*)b.data_ptr()); break;
  case 2: hipLaunchKernelGGL(t_2b, dim3(C / 64, R / 64), dim3(256), 0, s, (const v8*)a.data_ptr(), (u16*)b.data_ptr(), R, C); break;
  case 3: hipLaunchKernelGGL(t_lds, dim3(C / 64, R / 64), dim3(256), 0, s, (const v8*)a.data_ptr(), (v8*)b.data_ptr(), R, C); break;
  case 4: hipLaunchKernelGGL(t_reg, dim3(C / 128, R / 128), dim3(256), 0, s, (const v8*)a.data_ptr(), (v8*)b.data_ptr(), R, C); break;
  }
}
"""
ARMS = {"copy, direct 16B": 0, "copy, through LDS": 1, "transpose, 16B loads + 2B stores": 2,
        "transpose, XOR-swizzled LDS tile, 16B both": 3, "transpose, in-register 8x8, 16B both": 4}


def build():
    return load_inline(name="kb_ldsstage_v1", cpp_sources="void launch(int which, torch::Tensor a, torch::Tensor b);",
                       cuda_sources="#include <ATen/hip/HIPContext.h>\n#define at_cuda_stub\n" + SRC.replace(
                           "at::cuda::getCurrentCUDAStream()", "at::hip::getCurrentHIPStream()"),
                       functions=["launch"], extra_cuda_cflags=["-O3"], verbose=False)

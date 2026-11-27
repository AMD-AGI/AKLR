#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
#ifndef HINTS
#define HINTS
#endif
__global__ void k(const float4* __restrict__ in, float4* __restrict__ out, f4* __restrict__ acc, float a, float a1, float a2, float a3, float b) {
  int t = threadIdx.x;
  f4 c0 = {0, 0, 0, 0}, c1 = c0, c2 = c0, c3 = c0;
  float4 l0 = in[t], l1 = in[t + 256], l2 = in[t + 512], l3 = in[t + 768];
  c0 = __builtin_amdgcn_mfma_f32_16x16x4f32(a, b, c0, 0, 0, 0);
  c1 = __builtin_amdgcn_mfma_f32_16x16x4f32(a1, b, c1, 0, 0, 0);
  c2 = __builtin_amdgcn_mfma_f32_16x16x4f32(a2, b, c2, 0, 0, 0);
  c3 = __builtin_amdgcn_mfma_f32_16x16x4f32(a3, b, c3, 0, 0, 0);
  HINTS
  out[t] = make_float4(l0.x + l1.x + l2.x + l3.x, l0.y + l1.y + l2.y + l3.y, l0.z + l1.z + l2.z + l3.z, l0.w + l1.w + l2.w + l3.w);
  acc[t] = c0 + c1 + c2 + c3;
}

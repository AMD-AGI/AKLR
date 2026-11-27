#include <hip/hip_runtime.h>
#include <stdint.h>
#define LDSW 1024
#define K(SIZE,OFF,name) \
__global__ void k_##name(const uint32_t* src, const int* perm, uint32_t* out, int m0_dw, uint32_t sentinel) { \
  __shared__ uint32_t lds[LDSW]; int t = threadIdx.x; \
  for (int i = t; i < LDSW; i += blockDim.x) lds[i] = sentinel ^ blockIdx.x; \
  __syncthreads(); \
  const uint32_t* g = src + perm[t] * 4 + blockIdx.x * 1024; \
  __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)g, (__attribute__((address_space(3))) void*)(lds + m0_dw), SIZE, OFF, 0); \
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads(); \
  for (int i = t; i < LDSW; i += blockDim.x) out[blockIdx.x * LDSW + i] = lds[i]; } \
extern "C" void name(const void* s,const int* p,void* o,int m0,unsigned sen,int blocks){ \
  hipLaunchKernelGGL(k_##name, dim3(blocks), dim3(64), 0, 0, (const uint32_t*)s, p, (uint32_t*)o, m0, sen);}
K(4,0,d1_o0)
K(16,0,d4_o0)
K(12,0,d3_o0)
K(16,64,d4_p64)
K(16,-64,d4_m64)
K(4,64,d1_p64)
K(4,-64,d1_m64)

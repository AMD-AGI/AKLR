#include <hip/hip_runtime.h>
#include <stdint.h>
// dynamic LDS of `alloc` bytes; fill `alloc/4` dwords with sentinel^block; DMA a d4/d1 wave load at m0_b bytes;
// dump `ndump` dwords (may read past the allocation: ds_read out of range returns 0)
#define K(SIZE,name) \
__global__ void k_##name(const uint32_t* src, uint32_t* out, int m0_b, uint32_t sentinel, int alloc, int ndump, int sleep) { \
  extern __shared__ uint32_t lds[]; int t = threadIdx.x; \
  for (int i = t; i < alloc/4; i += blockDim.x) lds[i] = sentinel ^ blockIdx.x; \
  __syncthreads(); \
  const uint32_t* g = src + t * (SIZE/4) + (blockIdx.x & 1023) * 256; \
  __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)g, (__attribute__((address_space(3))) void*)((char*)lds + m0_b), SIZE, 0, 0); \
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads(); \
  for (int s = 0; s < sleep; ++s) __builtin_amdgcn_s_sleep(127); \
  __syncthreads(); \
  volatile uint32_t* v = lds; \
  for (int i = t; i < ndump; i += blockDim.x) out[(size_t)blockIdx.x * ndump + i] = v[i]; } \
extern "C" void name(const void* s,void* o,int m0,unsigned sen,int alloc,int ndump,int blocks,int sleep){ \
  hipLaunchKernelGGL(k_##name, dim3(blocks), dim3(64), alloc, 0, (const uint32_t*)s, (uint32_t*)o, m0, sen, alloc, ndump, sleep);}
K(4,c1)
K(16,c4)

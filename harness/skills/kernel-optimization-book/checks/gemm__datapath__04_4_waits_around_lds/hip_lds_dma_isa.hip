#include <hip/hip_runtime.h>
#define L3(p) ((__attribute__((address_space(3))) void*)(p))
// read index known only at run time: may alias either DMA destination
extern "C" __global__ void dma_then_read_any(int* __restrict__ g, int* __restrict__ out, int idx) {
  __shared__ int lds[2048];
  int t = threadIdx.x;
  __builtin_amdgcn_global_load_lds(g + 4 * t, L3(lds), 16, 0, 0);
  __builtin_amdgcn_global_load_lds(g + 1024 + 4 * t, L3(lds + 1024), 16, 0, 0);
  asm volatile("s_waitcnt vmcnt(1)\n\ts_barrier" ::: "memory");
  out[t] = lds[(idx + t) & 2047];
}
// no asm wait at all: what does the compiler put before the read of the first slot
extern "C" __global__ void dma_then_read_noasm(int* __restrict__ g, int* __restrict__ out) {
  __shared__ int lds[2048];
  int t = threadIdx.x;
  __builtin_amdgcn_global_load_lds(g + 4 * t, L3(lds), 16, 0, 0);
  __builtin_amdgcn_global_load_lds(g + 1024 + 4 * t, L3(lds + 1024), 16, 0, 0);
  __builtin_amdgcn_s_barrier();
  out[t] = lds[t * 4 + 1];
}

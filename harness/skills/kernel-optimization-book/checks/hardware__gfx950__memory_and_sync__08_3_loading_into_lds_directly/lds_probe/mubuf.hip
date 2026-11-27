#include <hip/hip_runtime.h>
#include <stdint.h>
// MUBUF buffer_load_dword(x4) lds: rsrc with num_records bytes; LDS prefilled with sentinel; dump 1024 dwords
#define K(SIZE,name) \
__global__ void k_##name(const uint32_t* src, uint32_t* out, int num_records, uint32_t sentinel, int voff_mul) { \
  __shared__ uint32_t lds[1024]; int t = threadIdx.x; \
  for (int i = t; i < 1024; i += blockDim.x) lds[i] = sentinel; \
  __syncthreads(); \
  __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)src, (short)0, num_records, 0x00020000); \
  __builtin_amdgcn_raw_ptr_buffer_load_lds(r, (__attribute__((address_space(3))) void*)lds, SIZE, t * SIZE * voff_mul, 0, 0, 0); \
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads(); \
  for (int i = t; i < 1024; i += blockDim.x) out[i] = lds[i]; } \
extern "C" void name(const void* s,void* o,int nr,unsigned sen,int voff_mul){ \
  hipLaunchKernelGGL(k_##name, dim3(1), dim3(64), 0, 0, (const uint32_t*)s, (uint32_t*)o, nr, sen, voff_mul);}
K(4,b1)
K(16,b4)
// LDS-side clamp of MUBUF: dynamic LDS of `alloc` bytes filled with sentinel, x4 buffer DMA at m0_b, dump ndump dwords
__global__ void k_bm4(const uint32_t* src, uint32_t* out, int m0_b, uint32_t sentinel, int alloc, int ndump) {
  extern __shared__ uint32_t lds[]; int t = threadIdx.x;
  for (int i = t; i < alloc/4; i += blockDim.x) lds[i] = sentinel;
  __syncthreads();
  __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)src, (short)0, 1 << 20, 0x00020000);
  __builtin_amdgcn_raw_ptr_buffer_load_lds(r, (__attribute__((address_space(3))) void*)((char*)lds + m0_b), 16, t * 16, 0, 0, 0);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); __syncthreads();
  volatile uint32_t* v = lds;
  for (int i = t; i < ndump; i += blockDim.x) out[i] = v[i]; }
extern "C" void bm4(const void* s,void* o,int m0,unsigned sen,int alloc,int ndump){
  hipLaunchKernelGGL(k_bm4, dim3(1), dim3(64), alloc, 0, (const uint32_t*)s, (uint32_t*)o, m0, sen, alloc, ndump);}

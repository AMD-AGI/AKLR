// LDS bank probe: every lane of a wave issues ds_read/ds_write of W dwords at dword address lane*STRIDE (runtime),
// 8 instructions then s_waitcnt lgkmcnt(0), ITERS times. Waves of a workgroup share the same addresses.
#include <hip/hip_runtime.h>
typedef unsigned u1;
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));

__device__ inline unsigned fold(u1 v) { return v; }
__device__ inline unsigned fold(u2 v) { return v.x ^ v.y; }
__device__ inline unsigned fold(u4 v) { return v.x ^ v.y ^ v.z ^ v.w; }

#define READ8(INS, T)                                                                                  \
  T r0, r1, r2, r3, r4, r5, r6, r7;                                                                    \
  asm volatile(INS " %0, %1" : "=v"(r0) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r1) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r2) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r3) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r4) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r5) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r6) : "v"(addr));                                                  \
  asm volatile(INS " %0, %1" : "=v"(r7) : "v"(addr));                                                  \
  asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3), "+v"(r4), "+v"(r5),   \
               "+v"(r6), "+v"(r7));                                                                    \
  acc ^= fold(r0) ^ fold(r1) ^ fold(r2) ^ fold(r3) ^ fold(r4) ^ fold(r5) ^ fold(r6) ^ fold(r7);

#define WRITE8(INS, T)                                                                                 \
  for (int j = 0; j < 8; ++j) asm volatile(INS " %0, %1" ::"v"(addr), "v"(val));                       \
  asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(val));                                                    \
  val += (T)1;

#define KERNEL(NAME, BODY, INS, T)                                                                     \
  extern "C" __global__ void NAME(unsigned* out, int stride, int iters) {                              \
    __shared__ unsigned lds[4096 + 64];                                                                \
    for (int i = threadIdx.x; i < 4096 + 64; i += blockDim.x) lds[i] = i * 2654435761u;                \
    __syncthreads();                                                                                   \
    unsigned lane = threadIdx.x & 63;                                                                  \
    unsigned addr = (unsigned)(uintptr_t)(&lds[0]) + lane * stride * 4;                                \
    unsigned acc = 0;                                                                                  \
    T val = (T)threadIdx.x;                                                                            \
    (void)val;                                                                                         \
    for (int it = 0; it < iters; ++it) { BODY(INS, T) }                                                \
    __syncthreads();                                                                                   \
    acc ^= lds[threadIdx.x];                                                                           \
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;                                                  \
  }

KERNEL(rd_b32, READ8, "ds_read_b32", u1)
KERNEL(rd_b64, READ8, "ds_read_b64", u2)
KERNEL(rd_b128, READ8, "ds_read_b128", u4)
KERNEL(wr_b32, WRITE8, "ds_write_b32", u1)
KERNEL(wr_b64, WRITE8, "ds_write_b64", u2)
KERNEL(wr_b128, WRITE8, "ds_write_b128", u4)

// Gather + pack probe for moe/grouped_lowprec.md section 2, line 68 (E35).
// Thread t owns 8 useful dwords: output row t/8 (64 dwords = 256 B), columns (t%8)*8 .. +7. It gathers them from
// source row rowidx[t/8] (dword loads, identical in both arms), runs PAD rounds of integer mixing per dword (the
// VALU knob), and stores the 32 B either as eight buffer_store_dword (X4=0: per instruction, 64 lanes 32 B apart)
// or as two buffer_store_dwordx4 (X4=1) at the same addresses. Same VALU in both arms; only the store width differs.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v4i __attribute__((ext_vector_type(4)));

#ifndef X4
#define X4 1
#endif
#ifndef PAD
#define PAD 0
#endif

__device__ inline v4i rsrc_of(const void* p) {
  uint64_t a = (uint64_t)p;
  v4i r;
  r.x = __builtin_amdgcn_readfirstlane((int)(uint32_t)a);
  r.y = __builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32));
  r.z = (int)0xffffffffu;
  r.w = 0x00020000;
  return r;
}

extern "C" __global__ void __launch_bounds__(256) gather(const uint32_t* __restrict__ src, const int* __restrict__ rowidx,
                                                         uint32_t* dst) {
  int t = blockIdx.x * 256 + threadIdx.x;
  int row = t >> 3, col = (t & 7) * 8;
  const uint32_t* s = src + (long)rowidx[row] * 64 + col;
  uint32_t d[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) d[j] = s[j];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    uint32_t v = d[j];
#pragma unroll
    for (int p = 0; p < PAD; ++p) v = (v ^ (v >> 7)) + (0x9e3779b1u ^ (uint32_t)p);
    d[j] = v;
  }
  v4i rs = rsrc_of(dst);
  int soff = __builtin_amdgcn_readfirstlane(blockIdx.x * 256 * 32);
  int vo = threadIdx.x * 32;
#if X4
  v4i a = {(int)d[0], (int)d[1], (int)d[2], (int)d[3]};
  v4i b = {(int)d[4], (int)d[5], (int)d[6], (int)d[7]};
  asm volatile("buffer_store_dwordx4 %0, %2, %3, %4 offen\n\t"
               "buffer_store_dwordx4 %1, %2, %3, %4 offen offset:16\n\t"
               "s_waitcnt vmcnt(0)"
               :: "v"(a), "v"(b), "v"(vo), "s"(rs), "s"(soff) : "memory");
#else
  asm volatile("buffer_store_dword %0, %8, %9, %10 offen\n\t"
               "buffer_store_dword %1, %8, %9, %10 offen offset:4\n\t"
               "buffer_store_dword %2, %8, %9, %10 offen offset:8\n\t"
               "buffer_store_dword %3, %8, %9, %10 offen offset:12\n\t"
               "buffer_store_dword %4, %8, %9, %10 offen offset:16\n\t"
               "buffer_store_dword %5, %8, %9, %10 offen offset:20\n\t"
               "buffer_store_dword %6, %8, %9, %10 offen offset:24\n\t"
               "buffer_store_dword %7, %8, %9, %10 offen offset:28\n\t"
               "s_waitcnt vmcnt(0)"
               :: "v"(d[0]), "v"(d[1]), "v"(d[2]), "v"(d[3]), "v"(d[4]), "v"(d[5]), "v"(d[6]), "v"(d[7]),
                  "v"(vo), "s"(rs), "s"(soff) : "memory");
#endif
}

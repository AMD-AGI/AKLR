// M0-sign probes for gemm/correctness.md section 5. The whole 160 KiB of gfx950 LDS is one array filled with -1,
// so a write that wraps anywhere inside LDS is seen. Source = arange + 1.
//  single: one wave, M0 = M0V, voffset = lane*16, one buffer_load_dwordx4 ... offen offset:OFF lds.
//  ring:   4 waves; wave w owns the 1 KiB window at w*1024 (+ SLOT*4096); M0 = window - SKEW and the immediate
//          is SKEW, so every wave's sum names its own window (the "pre-decremented base" of a ring slot).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v4i __attribute__((ext_vector_type(4)));
#define STR2(x) #x
#define STR(x) STR2(x)
#ifndef OFF
#define OFF 0
#endif
#ifndef M0V
#define M0V 0
#endif
#ifndef SKEW
#define SKEW 1024
#endif
#ifndef SLOT
#define SLOT 0
#endif
#define NLDS (160 * 1024 / 4)

__device__ inline v4i rsrc_of(const void* p) {
  uint64_t a = (uint64_t)p;
  v4i r;
  r.x = __builtin_amdgcn_readfirstlane((int)(uint32_t)a);
  r.y = __builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32));
  r.z = 1 << 20;
  r.w = 0x00020000;
  return r;
}

extern "C" __global__ void __launch_bounds__(256) single(const int* src, int* out) {
  __shared__ int lds[NLDS];
  for (int i = threadIdx.x; i < NLDS; i += blockDim.x) ((volatile int*)lds)[i] = -1;
  __syncthreads();
  if (threadIdx.x < 64) {
    v4i rs = rsrc_of(src);
    int voff = threadIdx.x * 16;
    int base = __builtin_amdgcn_readfirstlane(M0V);
    asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, 0 offen offset:" STR(OFF) " lds\n\ts_waitcnt vmcnt(0)"
                 :: "s"(base), "v"(voff), "s"(rs) : "memory");
  }
  __syncthreads();
  for (int i = threadIdx.x; i < NLDS; i += blockDim.x) out[i] = ((volatile int*)lds)[i];
}

extern "C" __global__ void __launch_bounds__(256) ring(const int* src, int* out) {
  __shared__ int lds[NLDS];
  for (int i = threadIdx.x; i < NLDS; i += blockDim.x) ((volatile int*)lds)[i] = -1;
  __syncthreads();
  int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  v4i rs = rsrc_of(src);
  int voff = wave * 1024 + lane * 16 - SKEW;       // global address pre-decremented by the same skew
  int base = __builtin_amdgcn_readfirstlane(SLOT * 4096 + wave * 1024 - SKEW);
  asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, 0 offen offset:" STR(SKEW) " lds\n\ts_waitcnt vmcnt(0)"
               :: "s"(base), "v"(voff), "s"(rs) : "memory");
  __syncthreads();
  for (int i = threadIdx.x; i < NLDS; i += blockDim.x) out[i] = ((volatile int*)lds)[i];
}

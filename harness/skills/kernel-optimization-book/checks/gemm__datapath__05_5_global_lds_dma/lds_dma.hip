// LDS-DMA probes for gemm/datapath.md section 5.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v4i __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));

__device__ inline v4i rsrc_of(const void* p, uint32_t bytes) {
  uint64_t a = (uint64_t)p;
  v4i r;
  r.x = __builtin_amdgcn_readfirstlane((int)(uint32_t)a);
  r.y = __builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32));
  r.z = (int)bytes;
  r.w = 0x00020000;
  return r;
}

#define STR2(x) #x
#define STR(x) STR2(x)

// Placement: one wave, M0 = 0, voffset = lane*16, immediate OFF. LDS (8 KiB) zeroed first, dumped after.
#ifndef OFF
#define OFF 0
#endif
extern "C" __global__ void __launch_bounds__(64) imm_probe(const int* src, int* out) {
  __shared__ int lds[2048];
  int lane = threadIdx.x;
  for (int i = lane; i < 2048; i += 64) lds[i] = -1;
  __syncthreads();
  v4i rs = rsrc_of(src, 1 << 20);
  int voff = lane * 16;
  int base = 0;
  asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, 0 offen offset:" STR(OFF) " lds\n\ts_waitcnt vmcnt(0)"
               :: "s"(base), "v"(voff), "s"(rs) : "memory");
  __syncthreads();
  for (int i = lane; i < 2048; i += 64) out[i] = lds[i];
}

// Stream: every wave fills its own 4 KiB LDS window in groups of 4 steps of 1 KiB (wave-major, one 16 B DMA per lane).
//  IMM=0: one voffset VGPR per step and `s_add_u32 m0` before every DMA (immediate off)
//  IMM=1: one voffset VGPR, one `s_mov_b32 m0` per group, steps in the 12-bit immediate 0/1024/2048/3072
// The group's global base rides soffset (same in both arms). NMFMA bf16 MFMAs per group stand in for GEMM math.
#ifndef IMM
#define IMM 1
#endif
#ifndef NMFMA
#define NMFMA 0
#endif
extern "C" __global__ void __launch_bounds__(256) stream(const char* src, float* out, int groups, int wrap_mask) {
  __shared__ char lds[4 * 4096];
  int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  int gwave = blockIdx.x * 4 + wave;
  for (int i = threadIdx.x; i < 4096; i += 256) ((volatile int*)lds)[i] = 0;
  __syncthreads();
  v4i rs = rsrc_of(src, 0xffffffffu);
  int ldsbase = __builtin_amdgcn_readfirstlane(wave * 4096);
  int v0 = lane * 16;
#if !IMM
  int v1 = v0 + 1024, v2 = v0 + 2048, v3 = v0 + 3072;
#endif
  v4f acc = {0, 0, 0, 0};
  v8bf a, b;
  for (int i = 0; i < 8; ++i) { a[i] = (__bf16)(float)lane; b[i] = (__bf16)1.0f; }
  int wbase = __builtin_amdgcn_readfirstlane(gwave * groups * 4096);
  for (int g = 0; g < groups; ++g) {
    int soff = __builtin_amdgcn_readfirstlane((wbase + g * 4096) & wrap_mask);
#if IMM
    asm volatile(
        "s_mov_b32 m0, %0\n\t"
        "buffer_load_dwordx4 %1, %2, %3 offen offset:0 lds\n\t"
        "buffer_load_dwordx4 %1, %2, %3 offen offset:1024 lds\n\t"
        "buffer_load_dwordx4 %1, %2, %3 offen offset:2048 lds\n\t"
        "buffer_load_dwordx4 %1, %2, %3 offen offset:3072 lds\n\t"
        "s_waitcnt vmcnt(8)"
        :: "s"(ldsbase), "v"(v0), "s"(rs), "s"(soff) : "memory");
#else
    asm volatile(
        "s_add_u32 m0, %0, 0\n\t"
        "buffer_load_dwordx4 %1, %5, %6 offen lds\n\t"
        "s_add_u32 m0, %0, 1024\n\t"
        "buffer_load_dwordx4 %2, %5, %6 offen lds\n\t"
        "s_add_u32 m0, %0, 2048\n\t"
        "buffer_load_dwordx4 %3, %5, %6 offen lds\n\t"
        "s_add_u32 m0, %0, 3072\n\t"
        "buffer_load_dwordx4 %4, %5, %6 offen lds\n\t"
        "s_waitcnt vmcnt(8)"
        :: "s"(ldsbase), "v"(v0), "v"(v1), "v"(v2), "v"(v3), "s"(rs), "s"(soff) : "memory");
#endif
#pragma unroll
    for (int j = 0; j < NMFMA; ++j) acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, acc, 0, 0, 0);
  }
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  // checksum of the wave's LDS window so the fill is observable
  float s = acc[0] + acc[1] + acc[2] + acc[3];
  volatile const int* w = (volatile const int*)(lds + wave * 4096);
  for (int i = lane; i < 1024; i += 64) s += (float)(w[i] & 0xff);
  out[blockIdx.x * 256 + threadIdx.x] = s;
}

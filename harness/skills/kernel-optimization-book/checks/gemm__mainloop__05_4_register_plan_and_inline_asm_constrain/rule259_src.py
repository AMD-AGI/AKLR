"""Device source for the register-headroom test (line 259, E17): a 4-wave workgroup (one wave per SIMD: 128 KiB of
LDS keeps one workgroup per CU) loops REP times over KS=16 K steps; per step one A fragment per wave meets NB B
fragments read from LDS (one v_mfma_f32_16x16x32_bf16 each). Arm "hold": the wave's 16 A fragments are read from
LDS once and kept in 64 VGPRs. Arm "reread": they are read from LDS again every step (KS more ds_read_b128 per
repetition, 64 VGPRs freed, occupancy unchanged)."""

SRC = r'''
#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));
typedef __bf16 b8 __attribute__((ext_vector_type(8)));
#define KS 16
#define MF(a, b, c) __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(b8, a), __builtin_bit_cast(b8, b), c, 0, 0, 0)

extern "C" __global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(1, 1)))
k_ARM_NB(const i4* __restrict__ A, const i4* __restrict__ B, float* __restrict__ C, int rep) {
  __shared__ i4 la[4][KS][64];
  __shared__ i4 lb[KS][4][64];
  int t = threadIdx.x, w = t / 64, l = t % 64;
  for (int i = t; i < 4 * KS * 64; i += 256) ((i4*)la)[i] = A[i];
  for (int i = t; i < KS * 4 * 64; i += 256) ((i4*)lb)[i] = B[i];
  __syncthreads();
  f4 c[NB];
#pragma unroll
  for (int n = 0; n < NB; ++n) c[n] = (f4){0.f, 0.f, 0.f, 0.f};
#if HOLD
  i4 a[KS];
#pragma unroll
  for (int s = 0; s < KS; ++s) a[s] = la[w][s][l];
#endif
  for (int r = 0; r < rep; ++r) {
#pragma unroll
    for (int s = 0; s < KS; ++s) {
#if HOLD
      i4 as = a[s];
#else
      i4 as = la[w][s][l];
#endif
#pragma unroll
      for (int n = 0; n < NB; ++n) c[n] = MF(as, lb[s][n][l], c[n]);
    }
    asm volatile("" ::: "memory");   // the LDS reads of one repetition are not hoisted out of the loop
  }
#pragma unroll
  for (int n = 0; n < NB; ++n)
    for (int j = 0; j < 4; ++j) C[((blockIdx.x * 4 + w) * NB + n) * 256 + j * 64 + l] = c[n][j];
}
'''


def source(arm, nb):
    return SRC.replace("ARM", arm).replace("NB", str(nb)).replace("HOLD", "1" if arm == "hold" else "0")

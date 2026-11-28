// Throughput of v_mfma_scale_f32_*_f8f6f4 against v_mfma_f32_*_f8f6f4 in otherwise identical loops.
// FMT: 0 fp8 e4m3, 4 fp4 e2m1 (both operands). SHAPE: 16 (16x16x128) or 32 (32x32x64). SCALED: 0/1.
// NV: independent v_fma_f32 after each MFMA. Four independent accumulator chains, ITER iterations of 4 MFMAs.
#include <hip/hip_runtime.h>
#if FMT == 4
typedef int vin __attribute__((ext_vector_type(4)));
#define FMTS "cbsz:4 blgp:4"
#else
typedef int vin __attribute__((ext_vector_type(8)));
#define FMTS ""
#endif
#if SHAPE == 16
typedef float vacc __attribute__((ext_vector_type(4)));
#define OP "16x16x128"
#else
typedef float vacc __attribute__((ext_vector_type(16)));
#define OP "32x32x64"
#endif
#define STR2(x) #x
#define STR(x) STR2(x)

#if SCALED
#define MFMA(acc) asm volatile("v_mfma_scale_f32_" OP "_f8f6f4 %0, %1, %2, %0, %3, %4 op_sel_hi:[0,0,0] " FMTS \
                               : "+v"(acc) : "v"(a), "v"(b), "v"(sa), "v"(sb))
#else
#define MFMA(acc) asm volatile("v_mfma_f32_" OP "_f8f6f4 %0, %1, %2, %0 " FMTS : "+v"(acc) : "v"(a), "v"(b))
#endif
#define VALU() _Pragma("unroll") for (int j = 0; j < NV; ++j) \
    asm volatile("v_fma_f32 %0, %1, %2, %0" : "+v"(f[j & 15]) : "v"(x), "v"(y))

extern "C" __global__ void __launch_bounds__(256) mfma_loop(const int* in, float* out, int iters, int sa, int sb) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  vin a, b;
  for (int i = 0; i < (int)(sizeof(vin) / 4); ++i) { a[i] = in[(t * 16 + i) & 65535]; b[i] = in[(t * 16 + 8 + i) & 65535]; }
  vacc c0 = {}, c1 = {}, c2 = {}, c3 = {};
  float f[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  float x = 1.0001f + t * 1e-9f, y = 1e-7f;
  for (int it = 0; it < iters; ++it) {
    MFMA(c0); VALU();
    MFMA(c1); VALU();
    MFMA(c2); VALU();
    MFMA(c3); VALU();
  }
  asm volatile("s_nop 7\n s_nop 7" ::: "memory");
  float s = 0;
  for (int j = 0; j < 16; ++j) s += f[j];
  vacc r = c0 + c1 + c2 + c3;
  for (int i = 0; i < (int)(sizeof(vacc) / 4); ++i) out[t * 17 + i] = r[i];
  out[t * 17 + 16] = s;
}

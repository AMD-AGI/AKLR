// MFMA-only loops: scaled (v_mfma_scale_f32_*_f8f6f4) against unscaled (v_mfma_f32_*_f8f6f4) on the same operands.
// Constant zero scales make LLVM select the unscaled encoding (checked in the disassembly).
// Every wave writes the s_memtime cycles of its MFMA loop to cyc (the second ruler of the check).
// One kernel per (shape, format, accumulator chaining, scaled). Operands are read once; scales are kernel args.
#include <hip/hip_runtime.h>
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));

#define MF16(S, CB, BL, A, B, C) ((S) ? __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(A, B, C, CB, BL, 0, sa, 0, sb) \
                                      : __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(A, B, C, CB, BL, 0, 0, 0, 0))
#define MF32(S, CB, BL, A, B, C) ((S) ? __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(A, B, C, CB, BL, 0, sa, 0, sb) \
                                      : __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(A, B, C, CB, BL, 0, 0, 0, 0))

#define K16(NAME, S, CB, BL, NACC)                                                                     \
extern "C" __global__ void __launch_bounds__(256) NAME(const v8i* in, float* out, int iters, int sa, int sb, long long* cyc) { \
    v8i a = in[threadIdx.x], b = in[threadIdx.x + 256];                                                \
    v4f acc[NACC];                                                                                     \
    for (int j = 0; j < NACC; ++j) acc[j] = v4f{0, 0, 0, 0};                                           \
    long long t0 = __builtin_amdgcn_s_memtime();                                                     \
    for (int i = 0; i < iters; ++i) {                                                                  \
        _Pragma("unroll") for (int u = 0; u < 8; ++u) {                                                \
            _Pragma("unroll") for (int j = 0; j < NACC; ++j) acc[j] = MF16(S, CB, BL, a, b, acc[j]);   \
        }                                                                                              \
    }                                                                                                  \
    float s = 0; for (int j = 0; j < NACC; ++j) s += acc[j][0] + acc[j][1] + acc[j][2] + acc[j][3];   \
    long long t1 = __builtin_amdgcn_s_memtime();                                                     \
    if (threadIdx.x % 64 == 0) cyc[blockIdx.x * 4 + threadIdx.x / 64] = t1 - t0;                        \
    out[blockIdx.x * 256 + threadIdx.x] = s;                                                           \
}
#define K32(NAME, S, CB, BL, NACC)                                                                     \
extern "C" __global__ void __launch_bounds__(256) NAME(const v8i* in, float* out, int iters, int sa, int sb, long long* cyc) { \
    v8i a = in[threadIdx.x], b = in[threadIdx.x + 256];                                                \
    v16f acc[NACC];                                                                                    \
    for (int j = 0; j < NACC; ++j) acc[j] = v16f{0};                                                   \
    long long t0 = __builtin_amdgcn_s_memtime();                                                     \
    for (int i = 0; i < iters; ++i) {                                                                  \
        _Pragma("unroll") for (int u = 0; u < 8; ++u) {                                                \
            _Pragma("unroll") for (int j = 0; j < NACC; ++j) acc[j] = MF32(S, CB, BL, a, b, acc[j]);   \
        }                                                                                              \
    }                                                                                                  \
    float s = 0; for (int j = 0; j < NACC; ++j) for (int e = 0; e < 16; ++e) s += acc[j][e];           \
    long long t1 = __builtin_amdgcn_s_memtime();                                                     \
    if (threadIdx.x % 64 == 0) cyc[blockIdx.x * 4 + threadIdx.x / 64] = t1 - t0;                        \
    out[blockIdx.x * 256 + threadIdx.x] = s;                                                           \
}
// cbsz/blgp: 0 = fp8 e4m3, 2 = fp6 e2m3, 4 = fp4 e2m1
#define ALL16(F, CB) K16(m16_##F##_ind_u, 0, CB, CB, 8) K16(m16_##F##_ind_s, 1, CB, CB, 8) \
                     K16(m16_##F##_dep_u, 0, CB, CB, 1) K16(m16_##F##_dep_s, 1, CB, CB, 1)
#define ALL32(F, CB) K32(m32_##F##_ind_u, 0, CB, CB, 4) K32(m32_##F##_ind_s, 1, CB, CB, 4) \
                     K32(m32_##F##_dep_u, 0, CB, CB, 1) K32(m32_##F##_dep_s, 1, CB, CB, 1)
ALL16(fp8, 0) ALL16(fp6, 2) ALL16(fp4, 4)
ALL32(fp8, 0) ALL32(fp6, 2) ALL32(fp4, 4)

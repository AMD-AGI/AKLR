// Clamp-anchor cost probe for attention/schedule_sync.md line 156: an attention-like loop per wave,
//   S0, S1 = Q K_j (two 16x16x32 bf16 MFMAs) -> clamp anchors -> inline-asm v_cvt_pk_bf16_f32 packs P -> O += P V_j
// MODE 0: a v_min per element of S (8 per step); 1: one per 4-element vector (2 per step); 2: one per pair of
// vectors (1 per step: the group anchor, unsafe, timed only for the cost). cap is a runtime 1e30.
#include <hip/hip_runtime.h>
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

template <int MODE>
__device__ void body(const u32x4* __restrict__ in, float* __restrict__ out, float cap, int steps) {
  const int lane = threadIdx.x & 63;
  u32x4 q = in[lane], k = in[64 + lane], v = in[128 + lane];
  f32x4 o = {0, 0, 0, 0};
  const f32x4 z = {0, 0, 0, 0};
  for (int j = 0; j < steps; ++j) {
    u32x4 kj = k ^ (unsigned)(j & 7);
    f32x4 s0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, q), __builtin_bit_cast(bf16x8, kj), z, 0, 0, 0);
    f32x4 s1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, kj), __builtin_bit_cast(bf16x8, q), z, 0, 0, 0);
    if constexpr (MODE == 0) {
      for (int i = 0; i < 4; ++i) { s0[i] = __builtin_fminf(s0[i], cap); s1[i] = __builtin_fminf(s1[i], cap); }
    } else if constexpr (MODE == 1) {
      s0[0] = __builtin_fminf(s0[0], cap); s1[0] = __builtin_fminf(s1[0], cap);
    } else {
      s1[0] = __builtin_fminf(s1[0], cap);
    }
    u32x4 p;
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[0]) : "v"(s0[0]), "v"(s0[1]));
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[1]) : "v"(s0[2]), "v"(s0[3]));
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[2]) : "v"(s1[0]), "v"(s1[1]));
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[3]) : "v"(s1[2]), "v"(s1[3]));
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_nop 1");
    __builtin_amdgcn_sched_barrier(0);
    o = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, p), __builtin_bit_cast(bf16x8, v), o, 0, 0, 0);
  }
  *(f32x4*)(out + ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4) = o;
}

extern "C" __global__ __launch_bounds__(256) void per_element(const u32x4* in, float* out, float cap, int steps) { body<0>(in, out, cap, steps); }
extern "C" __global__ __launch_bounds__(256) void per_vector(const u32x4* in, float* out, float cap, int steps) { body<1>(in, out, cap, steps); }
extern "C" __global__ __launch_bounds__(256) void per_pair(const u32x4* in, float* out, float cap, int steps) { body<2>(in, out, cap, steps); }

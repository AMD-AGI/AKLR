// e4m3 -> bf16 for a bf16 MFMA, two ways (line 189 of attention/mfma_layout.md):
//   ONE_STEP: v_cvt_scalef32_pk_bf16_fp8 with scale 1.0, one instruction per pair of bytes
//   TWO_STEP: v_cvt_pk_f32_fp8 (pair -> two f32) then v_cvt_pk_bf16_f32 (two f32 -> packed bf16)
#include <hip/hip_runtime.h>
typedef __bf16 bf2 __attribute__((ext_vector_type(2)));
typedef float fl2 __attribute__((ext_vector_type(2)));

template <bool hi> __device__ __forceinline__ unsigned one_step(unsigned w) {
  bf2 r = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(w, 1.0f, hi);
  return __builtin_bit_cast(unsigned, r);
}
template <bool hi> __device__ __forceinline__ unsigned two_step(unsigned w) {
  fl2 f = __builtin_amdgcn_cvt_pk_f32_fp8(w, hi);
  bf2 r = {(__bf16)f[0], (__bf16)f[1]};
  return __builtin_bit_cast(unsigned, r);
}

// every lane converts one word of 4 codes: out[2i], out[2i+1] = bf16 pairs of bytes (0,1) and (2,3)
extern "C" __global__ void convert_one(const unsigned* in, unsigned* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { out[2 * i] = one_step<false>(in[i]); out[2 * i + 1] = one_step<true>(in[i]); }
}
extern "C" __global__ void convert_two(const unsigned* in, unsigned* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) { out[2 * i] = two_step<false>(in[i]); out[2 * i + 1] = two_step<true>(in[i]); }
}

// VALU-bound loop: 4 words (16 codes) per lane per iteration converted and folded into an xor
#define LOOP(NAME, CVT)                                                                         \
extern "C" __global__ __launch_bounds__(256) void NAME(const unsigned* in, unsigned* out, int iters) { \
  int i = blockIdx.x * blockDim.x + threadIdx.x;                                                \
  unsigned w0 = in[i & 255], w1 = in[(i + 1) & 255], w2 = in[(i + 2) & 255], w3 = in[(i + 3) & 255]; \
  unsigned acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;                                              \
  for (int k = 0; k < iters; ++k) {                                                             \
    acc0 ^= CVT<false>(w0 ^ acc0) + CVT<true>(w0 + acc0);                                              \
    acc1 ^= CVT<false>(w1 ^ acc1) + CVT<true>(w1 + acc1);                                              \
    acc2 ^= CVT<false>(w2 ^ acc2) + CVT<true>(w2 + acc2);                                              \
    acc3 ^= CVT<false>(w3 ^ acc3) + CVT<true>(w3 + acc3);                                              \
  }                                                                                             \
  unsigned s = acc0 ^ acc1 ^ acc2 ^ acc3;                                                       \
  if (s == 0x12345678u) out[0] = s;                                                             \
}
LOOP(loop_one, one_step)
LOOP(loop_two, two_step)

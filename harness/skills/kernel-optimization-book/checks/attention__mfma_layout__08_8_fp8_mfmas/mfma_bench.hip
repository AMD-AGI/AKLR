// MFMA throughput probe: every wave runs ITERS x CH MFMAs of one form on register operands.
// Two operand sets alternate between MFMAs, so the multiplier inputs change every MFMA.
// CH independent accumulators (CH=1: each MFMA waits for the previous one). cycles[wave] = s_memtime delta.
#include <hip/hip_runtime.h>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef float f16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf8 __attribute__((ext_vector_type(8)));
typedef int i8 __attribute__((ext_vector_type(8)));

#define BODY(ACC_T, A_T, B_T, CALL)                                                        \
  int lane = threadIdx.x & 63;                                                             \
  const A_T a0 = ((const A_T*)src)[lane], a1 = ((const A_T*)src)[64 + lane];               \
  const B_T b0 = ((const B_T*)src)[128 + lane], b1 = ((const B_T*)src)[192 + lane];        \
  ACC_T acc[CH];                                                                           \
  for (int c = 0; c < CH; ++c) acc[c] = (ACC_T){};                                         \
  long t0 = __builtin_amdgcn_s_memtime();                                                  \
  for (int i = 0; i < iters; ++i) {                                                        \
    _Pragma("unroll") for (int c = 0; c < CH; ++c) { auto a = c & 1 ? a1 : a0; auto b = c & 1 ? b1 : b0; acc[c] = CALL; }                          \
  }                                                                                        \
  long t1 = __builtin_amdgcn_s_memtime();                                                  \
  float s = 0.f;                                                                           \
  for (int c = 0; c < CH; ++c) s += acc[c][0] + acc[c][3];                                 \
  int wave = (blockIdx.x * blockDim.x + threadIdx.x) >> 6;                                 \
  if (s == 12345.f) out[0] = s;                                                            \
  if (lane == 0) cycles[wave] = t1 - t0;

#define KERNELS(CH)                                                                                         \
extern "C" __global__ __launch_bounds__(256) void bf16_32x32x16_c##CH(const int* src, float* out, long* cycles, int iters) {       \
  BODY(f16, bf8, bf8, __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, acc[c], 0, 0, 0)) }                    \
extern "C" __global__ __launch_bounds__(256) void fp8_32x32x16_c##CH(const int* src, float* out, long* cycles, int iters) {        \
  BODY(f16, long, long, __builtin_amdgcn_mfma_f32_32x32x16_fp8_fp8(a, b, acc[c], 0, 0, 0)) }               \
extern "C" __global__ __launch_bounds__(256) void f8f6f4_32x32x64_c##CH(const int* src, float* out, long* cycles, int iters) {     \
  BODY(f16, i8, i8, __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a, b, acc[c], 0, 0, 0, 0, 0, 0)) }     \
extern "C" __global__ __launch_bounds__(256) void f8f6f4s_32x32x64_c##CH(const int* src, float* out, long* cycles, int iters) {    \
  BODY(f16, i8, i8, __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a, b, acc[c], 0, 0, 0, 0x7f7f7f7f, 0, 0x7f7f7f7f)) } \
extern "C" __global__ __launch_bounds__(256) void bf16_16x16x32_c##CH(const int* src, float* out, long* cycles, int iters) {       \
  BODY(f4, bf8, bf8, __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, acc[c], 0, 0, 0)) }                     \
extern "C" __global__ __launch_bounds__(256) void fp8_16x16x32_c##CH(const int* src, float* out, long* cycles, int iters) {        \
  BODY(f4, long, long, __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, acc[c], 0, 0, 0)) }                \
extern "C" __global__ __launch_bounds__(256) void f8f6f4_16x16x128_c##CH(const int* src, float* out, long* cycles, int iters) {    \
  BODY(f4, i8, i8, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, acc[c], 0, 0, 0, 0, 0, 0)) }     \
extern "C" __global__ __launch_bounds__(256) void f8f6f4s_16x16x128_c##CH(const int* src, float* out, long* cycles, int iters) {   \
  BODY(f4, i8, i8, __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, acc[c], 0, 0, 0, 0x7f7f7f7f, 0, 0x7f7f7f7f)) }

#define CH 1
KERNELS(1)
#undef CH
#define CH 8
KERNELS(8)

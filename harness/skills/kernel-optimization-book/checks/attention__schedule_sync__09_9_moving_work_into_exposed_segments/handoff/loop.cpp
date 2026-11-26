// Hand-off probe for attention/schedule_sync.md section 9: one loop step of a backward-like body per wave,
//   [FENCE: 4 ds_write_b128 to a scratch LDS buffer]
//   GEMM2: G=8 MFMAs (16x16x32 bf16) on operands already in registers, 4 accumulators
//   [FENCE: __syncthreads, i.e. s_waitcnt lgkmcnt(0) + s_barrier: the tail of GEMM2 covers the writes' drain]
//   burst: DEPTH ds_read_b128 (the exposed segment's reads)
//   [PLACE 0: the last DOSE MFMAs of GEMM2, handed here, right after the burst, ahead of its first wait]
//   GEMM3: T=8 MFMAs, MFMA t waits for read t, then issues read t+DEPTH (a register ring of depth DEPTH)
//   [PLACE 1: the DOSE handed MFMAs after the whole GEMM3]
// Every arm does the same MFMAs in the same per-accumulator order: outputs are bitwise equal across arms.
// sched_barrier(0) pins every segment boundary; LLVM inserts the graded lgkmcnt waits.
#include <hip/hip_runtime.h>
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
#define SB __builtin_amdgcn_sched_barrier(0)
#define MFMA(a, b, c) __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c, 0, 0, 0)

template <int DOSE, int PLACE, int DEPTH, int FENCE>
__device__ void body(const u32x4* __restrict__ in, float* __restrict__ out, int steps) {
  constexpr int G = 8, T = 8;
  __shared__ u32x4 R[16 * 64];
  __shared__ u32x4 W[4 * 256];
  const int tid = threadIdx.x, lane = tid & 63;
  for (int i = tid; i < 16 * 64; i += blockDim.x) R[i] = in[i];
  const u32x4 a2 = in[1024 + lane], b2 = in[1088 + lane], bk = in[1152 + lane];
  __syncthreads();
  f32x4 acc2[4], acc3[4];
  for (int i = 0; i < 4; ++i) { acc2[i] = f32x4{0, 0, 0, 0}; acc3[i] = f32x4{0, 0, 0, 0}; }
  for (int j = 0; j < steps; ++j) {
    const int base = (j * T) & 15;
    if constexpr (FENCE) {
      u32x4 w = a2 ^ (unsigned)j;
      for (int k = 0; k < 4; ++k) W[k * 256 + tid] = w;
    }
    SB;
    for (int i = 0; i < G - DOSE; ++i) { acc2[i & 3] = MFMA((i & 1) ? a2 : b2, b2, acc2[i & 3]); }
    SB;
    if constexpr (FENCE) { __syncthreads(); SB; }
    u32x4 r[T];
    for (int t = 0; t < DEPTH && t < T; ++t) r[t] = R[((base + t) & 15) * 64 + lane];
    SB;
    if constexpr (PLACE == 0) {
      for (int i = G - DOSE; i < G; ++i) { acc2[i & 3] = MFMA((i & 1) ? a2 : b2, b2, acc2[i & 3]); }
      SB;
    }
    for (int t = 0; t < T; ++t) {
      acc3[t & 3] = MFMA(r[t], bk, acc3[t & 3]);
      SB;
      if (t + DEPTH < T) { r[t + DEPTH] = R[((base + t + DEPTH) & 15) * 64 + lane]; SB; }
    }
    if constexpr (PLACE == 1) {
      for (int i = G - DOSE; i < G; ++i) { acc2[i & 3] = MFMA((i & 1) ? a2 : b2, b2, acc2[i & 3]); }
      SB;
    }
  }
  f32x4 s = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) s += acc2[i] + 2.0f * acc3[i];
  if constexpr (FENCE) { __syncthreads(); s[0] += (float)W[(tid + 64) & 1023][0]; }
  *(f32x4*)(out + ((size_t)blockIdx.x * blockDim.x + tid) * 4) = s;
}

#include "arms.inc"

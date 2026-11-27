// LDS-write placement probe for gemm/schedule_and_locality.md section 5. One wave's loop step, occupancy 1
// (256 blocks x 4 waves on 256 CUs), PRESS extra u32 VGPRs held live across every step (the register headroom axis):
//   PREV: 8 MFMAs (16x16x32 bf16) into accA[0..3]; w = accA[0] (final after MFMA 4) packed to bf16, + global data g
//   M2:   8 independent MFMAs into accB
//   4 ds_write_b128 of w, then __syncthreads (lgkmcnt(0) + s_barrier), then 4 ds_read_b128 of a neighbour's w -> 4 MFMAs
//   NL global loads of a later step's g (16 B each per lane), consumed DIST steps later (1 or 2)
// Arms (PLACE) move only where the 4 ds_writes / the next loads are issued:
//   0 late:   writes after M2, right before the wait; loads after the reads (the baseline)
//   1 early:  writes as soon as w is ready (after PREV + pack), M2 covers them; loads after the reads
//   2 insert: writes late, the loads inserted between the writes and the wait (their live range starts earlier)
//   3 inprev: writes inside the PREV MFMA stream, right after accA[0]'s last MFMA (waits on that MFMA's result)
// Every arm does the same operations on the same values: outputs are bitwise equal across arms.
#include <hip/hip_runtime.h>
typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
#define SB __builtin_amdgcn_sched_barrier(0)
#define MFMA(a, b, c) __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c, 0, 0, 0)

__device__ inline u32x4 pack(f32x4 a, f32x4 b, u32x4 g) {
  u32x4 w;
  for (int e = 0; e < 4; ++e) {
    __bf16 lo = (__bf16)(a[e] * 0.25f), hi = (__bf16)(b[e] * 0.25f);
    w[e] = ((unsigned)__builtin_bit_cast(unsigned short, lo) | ((unsigned)__builtin_bit_cast(unsigned short, hi) << 16)) ^ (g[e] & 0x00010001u);
  }
  return w;
}

// PRESS/4 vectors of 4 u32 held in VGPRs: a nested struct (not an array) so SROA keeps every one in registers
template <int N> struct Hold {
  u32x4 v; Hold<N - 1> rest;
  __device__ void init(const u32x4* in, int lane) {
    v = in[128 + ((lane + N) & 255)] + (unsigned)N;
    rest.init(in, lane);
  }
  __device__ void touch() { asm volatile("" : "+v"(v)); rest.touch(); }
  __device__ unsigned sum() { unsigned s = 0; for (int e = 0; e < 4; ++e) s += v[e] * (N * 4 + e + 1); return s + rest.sum(); }
};
template <> struct Hold<0> {
  __device__ void init(const u32x4*, int) {}
  __device__ void touch() {}
  __device__ unsigned sum() { return 0; }
};

template <int PLACE, int NL>
__device__ inline void step(u32x4 (&g)[NL], int j, int dist, const u32x4 a, const u32x4 b, u32x4* W, const u32x4* __restrict__ gl,
                            size_t gbase, int tid, f32x4 (&accA)[4], f32x4 (&accB)[4], f32x4 (&accC)[4]) {
  u32x4 w[4];
  u32x4 gx = g[0];
  for (int l = 1; l < NL; ++l) gx ^= g[l];
  const size_t next = ((size_t)(j + dist) * 1024 + gbase) & 262143;
  for (int i = 0; i < 8; ++i) {
    accA[i & 3] = MFMA(a, b, accA[i & 3]);
    if (PLACE == 3 && i == 4) {
      SB;
      for (int k = 0; k < 4; ++k) { w[k] = pack(accA[0], accA[0], gx + (unsigned)k); W[k * 256 + tid] = w[k]; }
    }
    SB;
  }
  if (PLACE != 3) for (int k = 0; k < 4; ++k) w[k] = pack(accA[0], accA[0], gx + (unsigned)k);
  SB;
  if (PLACE == 1) { for (int k = 0; k < 4; ++k) W[k * 256 + tid] = w[k]; SB; }
  for (int i = 0; i < 8; ++i) { accB[i & 3] = MFMA(b, a, accB[i & 3]); SB; }
  if (PLACE == 0 || PLACE == 2) { for (int k = 0; k < 4; ++k) W[k * 256 + tid] = w[k]; SB; }
  if (PLACE == 2) { for (int l = 0; l < NL; ++l) g[l] = gl[(size_t)l * 262144 + next]; SB; }
  __syncthreads();
  SB;
  for (int k = 0; k < 4; ++k) { u32x4 r = W[k * 256 + ((tid + 64) & 255)]; accC[k] = MFMA(r, a, accC[k]); }
  SB;
  if (PLACE != 2) { for (int l = 0; l < NL; ++l) g[l] = gl[(size_t)l * 262144 + next]; SB; }
  __syncthreads();  // the next step overwrites W
}

// DIST 1: the loads of step j feed step j+1 (one buffer); DIST 2: they feed step j+2 (two buffers, latency covered)
template <int PLACE, int PRESS, int NL, int DIST>
__device__ void body(const u32x4* __restrict__ in, const u32x4* __restrict__ gl, float* __restrict__ out, int steps) {
  __shared__ u32x4 W[4 * 256];
  const int tid = threadIdx.x, lane = tid & 63;
  const u32x4 a = in[lane], b = in[64 + lane];
  Hold<PRESS / 4> p;
  p.init(in, lane);
  f32x4 accA[4], accB[4], accC[4];
  for (int i = 0; i < 4; ++i) { accA[i] = f32x4{0, 0, 0, 0}; accB[i] = accA[i]; accC[i] = accA[i]; }
  const size_t gbase = (size_t)blockIdx.x * 256 + tid;
  u32x4 g0[NL], g1[NL];
  for (int l = 0; l < NL; ++l) { g0[l] = gl[(size_t)l * 262144 + gbase]; g1[l] = gl[(size_t)l * 262144 + ((1024 + gbase) & 262143)]; }
  for (int j = 0; j < steps; j += 2) {
    p.touch();
    SB;
    step<PLACE, NL>(g0, j, DIST, a, b, W, gl, gbase, tid, accA, accB, accC);
    p.touch();
    SB;
    if constexpr (DIST == 2) step<PLACE, NL>(g1, j + 1, DIST, a, b, W, gl, gbase, tid, accA, accB, accC);
    else step<PLACE, NL>(g0, j + 1, DIST, a, b, W, gl, gbase, tid, accA, accB, accC);
  }
  f32x4 s = {0, 0, 0, 0};
  for (int i = 0; i < 4; ++i) s += accA[i] + 2.0f * accB[i] + 3.0f * accC[i];
  unsigned ps = p.sum();
  for (int l = 0; l < NL; ++l) ps ^= g0[l][0] ^ (DIST == 2 ? g1[l][1] : 0u);
  s[0] += (float)(ps & 0xffff);
  *(f32x4*)(out + ((size_t)blockIdx.x * blockDim.x + tid) * 4) = s;
}

#include "arms.inc"

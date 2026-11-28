// LDS bank-conflict probes. Every wave loops ITERS times over: 8 LDS ops of one kind, lane l at dword l*stride
// (+ k*256 bytes for op k, which keeps the bank pattern), then s_waitcnt lgkmcnt(0).
// Variants of the gap between the 8 ops and the wait (E4): GAP_NONE, GAP_ALU_BEFORE (32 independent v_add_u32
// between the ops and the wait), GAP_ALU_AFTER (the same 32 adds after the wait), GAP_LDS_BEFORE (8 extra
// clean ds_read_b32 between the ops and the wait), GAP_LDS_AFTER (the same after the wait).
#include <hip/hip_runtime.h>
typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));

#define ADD4 "v_add_u32 %0, %0, %4\n v_add_u32 %1, %1, %4\n v_add_u32 %2, %2, %4\n v_add_u32 %3, %3, %4\n"
#define ADDS32 asm volatile(ADD4 ADD4 ADD4 ADD4 ADD4 ADD4 ADD4 ADD4 : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3) : "v"(one))

#define R1(o) "ds_read_b32 %0, %1 offset:" #o "\n"
#define R2(o) "ds_read_b64 %0, %1 offset:" #o "\n"
#define R4(o) "ds_read_b128 %0, %1 offset:" #o "\n"
#define W1(o) "ds_write_b32 %0, %1 offset:" #o "\n"
#define W2(o) "ds_write_b64 %0, %1 offset:" #o "\n"
#define W4(o) "ds_write_b128 %0, %1 offset:" #o "\n"
#define EIGHT(M) M(0) M(256) M(512) M(768) M(1024) M(1280) M(1536) M(1792)

template <int OP>
__device__ __forceinline__ void lds8(unsigned addr, int4& r) {
  // the 8 ops write their results into the same register: only issue and the wait matter here
  if constexpr (OP == 0) { int v; asm volatile(EIGHT(R1) : "=&v"(v) : "v"(addr) : "memory"); r.x ^= v; }
  if constexpr (OP == 1) { v2i v; asm volatile(EIGHT(R2) : "=&v"(v) : "v"(addr) : "memory"); r.x ^= v.x; r.y ^= v.y; }
  if constexpr (OP == 2) { v4i v; asm volatile(EIGHT(R4) : "=&v"(v) : "v"(addr) : "memory"); r.x ^= v.x; r.w ^= v.w; }
  if constexpr (OP == 3) { asm volatile(EIGHT(W1) :: "v"(addr), "v"(r.x) : "memory"); }
  if constexpr (OP == 4) { v2i v = {r.x, r.y}; asm volatile(EIGHT(W2) :: "v"(addr), "v"(v) : "memory"); }
  if constexpr (OP == 5) { v4i v = {r.x, r.y, r.z, r.w}; asm volatile(EIGHT(W4) :: "v"(addr), "v"(v) : "memory"); }
}

#define WAIT asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory")

template <int OP, int GAP>
__device__ void body(int stride, int iters, int* out) {
  __shared__ int lds[16384];  // 64 KiB, statically: one block of 4 waves per CU at most 2 blocks per CU
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  unsigned base = (unsigned)(size_t)lds;
  // each wave of the block (mod 4) gets its own 16 KiB quarter, same bank pattern
  unsigned addr = base + (unsigned)(wave & 3) * 16384u + (unsigned)((lane * stride) % 2048) * 4u;
  unsigned clean = base + (unsigned)(wave & 3) * 16384u + 8192u + (unsigned)lane * 4u;
  int4 r = make_int4(lane, 1, 2, 3);
  int a0 = lane, a1 = 1, a2 = 2, a3 = 3, one = 1;
  for (int i = 0; i < iters; ++i) {
    lds8<OP>(addr, r);
    if constexpr (GAP == 1) ADDS32;
    if constexpr (GAP == 3) { int4 t = r; lds8<0>(clean, t); r.y ^= t.x; }
    WAIT;
    if constexpr (GAP == 2) ADDS32;
    if constexpr (GAP == 4) { int4 t = r; lds8<0>(clean, t); WAIT; r.y ^= t.x; }
  }
  if (lane == 0 && wave == 0) lds[1] = 0;
  if (r.x == 0x7fffffff && a0 == 0x7fffffff) out[0] = r.y + a1 + a2 + a3 + r.z + r.w;
}

#define K(OP, GAP) extern "C" __global__ void __launch_bounds__(1024) lds_op##OP##_gap##GAP(int stride, int iters, int* out) { body<OP, GAP>(stride, iters, out); }
K(0,0) K(1,0) K(2,0) K(3,0) K(4,0) K(5,0)
K(0,1) K(0,2) K(3,1) K(3,2) K(3,3) K(3,4) K(0,3) K(0,4)

// Probe of M0 as an LDS clamp on gfx950: one wave, dynamic LDS of `alloc` bytes.
#include <hip/hip_runtime.h>
typedef unsigned int u32;
typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));

#define PRE "s_mov_b32 m0, %[m]\n s_nop 1\n "
#define POST "\n s_waitcnt lgkmcnt(0)\n s_mov_b32 m0, -1\n s_nop 1"

extern "C" __global__ void probe(u32* out, int form, int m0i, int base, int fill_bytes) {
  extern __shared__ u32 lds[];
  out += blockIdx.x * 512;
  const u32 lane = threadIdx.x;
  const u32 m = __builtin_amdgcn_readfirstlane((u32)m0i);
  const u32 lds0 = (u32)(size_t)lds;
  for (u32 d = lane; d < (u32)fill_bytes / 4; d += 64) lds[d] = 0xA0000000u | d;
  __syncthreads();
  const u32 a = lds0 + (u32)base + 16 * lane;
  const u32 W = 0x50000000u | (lane << 4);
  u32x4 r = {0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu, 0xDEADBEEFu};
  switch (form) {
    case 0: { u32 v; asm volatile(PRE "ds_read_b32 %0, %1" POST : "=v"(v) : "v"(a), [m]"s"(m) : "memory"); r.x = v; break; }
    case 1: { u32x2 v; asm volatile(PRE "ds_read_b64 %0, %1" POST : "=v"(v) : "v"(a), [m]"s"(m) : "memory"); r.x = v.x; r.y = v.y; break; }
    case 2: { u32x4 v; asm volatile(PRE "ds_read_b128 %0, %1" POST : "=v"(v) : "v"(a), [m]"s"(m) : "memory"); r = v; break; }
    case 3: { u32x2 v; asm volatile(PRE "ds_read2_b32 %0, %1 offset1:1" POST : "=v"(v) : "v"(a), [m]"s"(m) : "memory"); r.x = v.x; r.y = v.y; break; }
    case 4: { u32 v; asm volatile(PRE "ds_read_u8 %0, %1" POST : "=v"(v) : "v"(a), [m]"s"(m) : "memory"); r.x = v; break; }
    case 5: { asm volatile(PRE "ds_write_b32 %0, %1" POST : : "v"(a), "v"(W), [m]"s"(m) : "memory"); break; }
    case 6: { u32x2 w = {W, W + 1}; asm volatile(PRE "ds_write_b64 %0, %1" POST : : "v"(a), "v"(w), [m]"s"(m) : "memory"); break; }
    case 7: { u32x4 w = {W, W + 1, W + 2, W + 3}; asm volatile(PRE "ds_write_b128 %0, %1" POST : : "v"(a), "v"(w), [m]"s"(m) : "memory"); break; }
    case 8: { asm volatile(PRE "ds_write2_b32 %0, %1, %2 offset1:1" POST : : "v"(a), "v"(W), "v"(W + 1), [m]"s"(m) : "memory"); break; }
    case 9: { u32 b = 0x77; asm volatile(PRE "ds_write_b8 %0, %1" POST : : "v"(a), "v"(b), [m]"s"(m) : "memory"); break; }
    case 10: { u32 one = 1; asm volatile(PRE "ds_add_u32 %0, %1" POST : : "v"(a), "v"(one), [m]"s"(m) : "memory"); break; }
    case 11: { u32 v, one = 1; asm volatile(PRE "ds_add_rtn_u32 %0, %1, %2" POST : "=v"(v) : "v"(a), "v"(one), [m]"s"(m) : "memory"); r.x = v; break; }
    case 12: { u32 v; asm volatile(PRE "ds_read_addtid_b32 %0" POST : "=v"(v) : [m]"s"(m) : "memory"); r.x = v; break; }
    case 13: { asm volatile(PRE "ds_write_addtid_b32 %0" POST : : "v"(W), [m]"s"(m) : "memory"); break; }
  }
  __syncthreads();
  u32x4 back;
  const u32 ba = (form == 13) ? lds0 + (u32)base + 4 * lane : a;  // addtid write: base is passed as M0's value
  asm volatile("s_mov_b32 m0, -1\n s_nop 1\n ds_read_b128 %0, %1\n s_waitcnt lgkmcnt(0)" : "=v"(back) : "v"(ba) : "memory");
  ((u32x4*)out)[lane] = r;
  ((u32x4*)out)[64 + lane] = back;
}

// Co-resident workgroups of 4096 B: each fills its 5120 B (the 1280 B granule round-up) with a tag of its own, all
// meet at a global barrier, each writes 1 KiB at `base` (past its allocation, where a neighbour's LDS would be if
// the write were not dropped), all meet again, and each counts the dwords of its own LDS that no longer hold its tag.
__device__ void grid_barrier(u32* counter, u32 target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT);
    while (__hip_atomic_load(counter, __ATOMIC_SEQ_CST, __HIP_MEMORY_SCOPE_AGENT) < target) __builtin_amdgcn_s_sleep(2);
  }
  __syncthreads();
}

extern "C" __global__ void neighbours(u32* out, u32* counters, int base, int do_write) {
  extern __shared__ u32 lds[];
  const u32 lane = threadIdx.x, wg = blockIdx.x;
  const u32 lds0 = (u32)(size_t)lds;
  for (u32 d = lane; d < 1280; d += 64) lds[d] = 0xA0000000u | (wg << 12) | d;
  grid_barrier(counters, gridDim.x);
  if (do_write) {
    const u32 a = lds0 + (u32)base + 16 * lane;
    u32x4 w = {0x50000000u | wg, 0x50000000u | wg, 0x50000000u | wg, 0x50000000u | wg};
    asm volatile("s_mov_b32 m0, -1\n s_nop 1\n ds_write_b128 %0, %1\n s_waitcnt lgkmcnt(0)" : : "v"(a), "v"(w) : "memory");
  }
  grid_barrier(counters + 1, gridDim.x);
  u32 foreign = 0;
  for (u32 d = lane; d < 1280; d += 64) foreign += lds[d] != (0xA0000000u | (wg << 12) | d);
  out[wg * 64 + lane] = foreign;
}

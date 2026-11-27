// One wave probes of the gfx950 LDS transpose reads (DS_READ_B64_TR_B16/B8/B4, DS_READ_B96_TR_B6).
// LDS byte i holds (i >> shift) & 0xff (shift 0 or 8, so two launches name every byte's address).
// Each lane reads at LDS byte address addr[lane] with EXEC = execmask; out holds 4 dwords per lane, preset 0xdeadbeef.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define PRO \
  __shared__ __attribute__((aligned(16))) uint8_t lds[8192]; \
  int t = threadIdx.x; \
  for (int i = t; i < 8192; i += 64) lds[i] = (uint8_t)((i >> shift) & 0xff); \
  __syncthreads(); \
  uint32_t a = addr[t] + (uint32_t)(uintptr_t)(__attribute__((address_space(3))) uint8_t*)lds;

#define K64(name, ins) \
extern "C" __global__ void name(uint32_t* out, const uint32_t* addr, uint64_t execmask, int shift) { \
  PRO \
  uint32_t r0 = 0xdeadbeef, r1 = 0xdeadbeef; \
  asm volatile("s_mov_b64 s[40:41], exec\n v_mov_b32 v32, %2\n v_mov_b32 v33, %3\n s_mov_b64 exec, %5\n" \
               ins " v[32:33], %4\n s_waitcnt lgkmcnt(0)\n s_mov_b64 exec, s[40:41]\n" \
               "v_mov_b32 %0, v32\n v_mov_b32 %1, v33\n" \
               : "=v"(r0), "=v"(r1) : "v"(r0), "v"(r1), "v"(a), "s"(execmask) : "s40", "s41", "v32", "v33", "memory"); \
  out[4 * t] = r0; out[4 * t + 1] = r1; }

// b96 at an even (v32) or an odd (v33) first VGPR
#define K96(name, R, A, B, C) \
extern "C" __global__ void name(uint32_t* out, const uint32_t* addr, uint64_t execmask, int shift) { \
  PRO \
  uint32_t r0 = 0xdeadbeef, r1 = 0xdeadbeef, r2 = 0xdeadbeef; \
  asm volatile("s_mov_b64 s[40:41], exec\n v_mov_b32 " A ", %3\n v_mov_b32 " B ", %4\n v_mov_b32 " C ", %5\n" \
               "s_mov_b64 exec, %7\n ds_read_b96_tr_b6 " R ", %6\n s_waitcnt lgkmcnt(0)\n s_mov_b64 exec, s[40:41]\n" \
               "v_mov_b32 %0, " A "\n v_mov_b32 %1, " B "\n v_mov_b32 %2, " C "\n" \
               : "=v"(r0), "=v"(r1), "=v"(r2) : "v"(r0), "v"(r1), "v"(r2), "v"(a), "s"(execmask) \
               : "s40", "s41", "v32", "v33", "v34", "v35", "memory"); \
  out[4 * t] = r0; out[4 * t + 1] = r1; out[4 * t + 2] = r2; }

K64(rd_b64, "ds_read_b64")
K64(tr_b16, "ds_read_b64_tr_b16")
K64(tr_b8, "ds_read_b64_tr_b8")
K64(tr_b4, "ds_read_b64_tr_b4")
K96(tr_b6_even, "v[32:34]", "v32", "v33", "v34")
K96(tr_b6_odd, "v[33:35]", "v33", "v34", "v35")

// Hand-encoded gfx950 scaled MFMA (v_mfma_ld_scale_b32 prefix + v_mfma_f32_16x16x128_f8f6f4), FP8 E4M3 A and B.
// Registers: D=C=v[0:3], A=v[4:11], B=v[12:19], scale A=v20, scale B=v21 (byte 0 of each lane, op_sel 0).
// Encodings from llvm-mc -mcpu=gfx950: the MFMA dword 0xd3ad0800 has ABID[0] (bit 11) set, 0xd3ad0000 has it clear.
#include <hip/hip_runtime.h>
#define LDS ".long 0xd3ac0000\n .long 0x00022b14\n"
#define MF_ABID1 ".long 0xd3ad0800\n .long 0x04021904\n"
#define MF_ABID0 ".long 0xd3ad0000\n .long 0x04021904\n"
#define NOPS "s_nop 7\n s_nop 7\n s_nop 7\n s_nop 7\n s_nop 7\n s_nop 7\n"
#define LOAD \
  "v_mov_b32 v4, %4\n v_mov_b32 v5, %5\n v_mov_b32 v6, %6\n v_mov_b32 v7, %7\n" \
  "v_mov_b32 v8, %8\n v_mov_b32 v9, %9\n v_mov_b32 v10, %10\n v_mov_b32 v11, %11\n" \
  "v_mov_b32 v12, %12\n v_mov_b32 v13, %13\n v_mov_b32 v14, %14\n v_mov_b32 v15, %15\n" \
  "v_mov_b32 v16, %16\n v_mov_b32 v17, %17\n v_mov_b32 v18, %18\n v_mov_b32 v19, %19\n" \
  "v_mov_b32 v20, %20\n v_mov_b32 v21, %21\n"
#define ZERO "v_mov_b32 v0, 0\n v_mov_b32 v1, 0\n v_mov_b32 v2, 0\n v_mov_b32 v3, 0\n"
#define STORE "v_mov_b32 %0, v0\n v_mov_b32 %1, v1\n v_mov_b32 %2, v2\n v_mov_b32 %3, v3\n"
#define ARGS(o) : "=&v"(o[0]), "=&v"(o[1]), "=&v"(o[2]), "=&v"(o[3]) \
  : "v"(A[0]), "v"(A[1]), "v"(A[2]), "v"(A[3]), "v"(A[4]), "v"(A[5]), "v"(A[6]), "v"(A[7]), \
    "v"(B[0]), "v"(B[1]), "v"(B[2]), "v"(B[3]), "v"(B[4]), "v"(B[5]), "v"(B[6]), "v"(B[7]), "v"(sa), "v"(sb) \
  : "v0","v1","v2","v3","v4","v5","v6","v7","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17", \
    "v18","v19","v20","v21"

// out: [mode][lane][4]. modes: 0 plain (no prefix, ABID0); 1 prefix+ABID1 (what LLVM emits); 2 prefix+ABID0;
// 3 plain right after a scaled one (its own zeroed accumulator); 4 plain with ABID1 and no prefix.
__global__ void k(const int* a, const int* b, float* out, int sa, int sb) {
  int l = threadIdx.x;
  int A[8], B[8];
  for (int i = 0; i < 8; i++) { A[i] = a[l * 8 + i]; B[i] = b[l * 8 + i]; }
  float o[4];
  asm volatile(LOAD ZERO NOPS MF_ABID0 NOPS STORE ARGS(o));
  for (int i = 0; i < 4; i++) out[(0 * 64 + l) * 4 + i] = o[i];
  asm volatile(LOAD ZERO NOPS LDS MF_ABID1 NOPS STORE ARGS(o));
  for (int i = 0; i < 4; i++) out[(1 * 64 + l) * 4 + i] = o[i];
  asm volatile(LOAD ZERO NOPS LDS MF_ABID0 NOPS STORE ARGS(o));
  for (int i = 0; i < 4; i++) out[(2 * 64 + l) * 4 + i] = o[i];
  // scaled then plain in one block: the plain one's result is kept
  asm volatile(LOAD ZERO NOPS LDS MF_ABID1 NOPS ZERO NOPS MF_ABID0 NOPS STORE ARGS(o));
  for (int i = 0; i < 4; i++) out[(3 * 64 + l) * 4 + i] = o[i];
  asm volatile(LOAD ZERO NOPS MF_ABID1 NOPS STORE ARGS(o));
  for (int i = 0; i < 4; i++) out[(4 * 64 + l) * 4 + i] = o[i];
}

extern "C" int launch(const int* a, const int* b, float* out, int sa, int sb) {
  hipLaunchKernelGGL(k, dim3(1), dim3(64), 0, 0, a, b, out, sa, sb);
  return (int)hipDeviceSynchronize();
}

// MFMA operand-field probes for gfx950 (matrix_core.md "Register files and operand fields"). One wave of 64 lanes.
// Lane l reads NA dwords of A at A[l*NA..], NB of B, NC floats of C; D (NC floats a lane) is pre-filled with the
// sentinel, so a lane the MFMA did not write keeps it. MODE bits [7:0] are set with s_setreg right before the MFMA
// and EXEC to (elo, ehi); both are restored right after (the s_nops cover the MFMA's result latency).
#include <hip/hip_runtime.h>
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));
typedef unsigned v4u __attribute__((ext_vector_type(4)));

#define ARGS const unsigned* A, const unsigned* B, const float* C, float* D, unsigned mode, unsigned elo, \
             unsigned ehi, unsigned sentinel
#define PRE(NA, NB) unsigned l = threadIdx.x; \
  unsigned m = __builtin_amdgcn_readfirstlane(mode), lo = __builtin_amdgcn_readfirstlane(elo), \
           hi = __builtin_amdgcn_readfirstlane(ehi); \
  float sent = __uint_as_float(sentinel); (void)m; (void)lo; (void)hi;
#define WAIT "s_nop 15\n s_nop 15\n s_nop 15\n"
#define SETUP "s_getreg_b32 %[old], hwreg(HW_REG_MODE, 0, 8)\n s_setreg_b32 hwreg(HW_REG_MODE, 0, 8), %[m]\n s_nop 3\n" \
              "s_mov_b64 %[sx], exec\n s_mov_b32 exec_lo, %[lo]\n s_mov_b32 exec_hi, %[hi]\n"
#define TEARDOWN WAIT "s_mov_b64 exec, %[sx]\n s_setreg_b32 hwreg(HW_REG_MODE, 0, 8), %[old]\n s_nop 3\n"

extern "C" __global__ void f32_16x16x4(ARGS) { PRE(1, 1)
  float a = __uint_as_float(A[l]), b = __uint_as_float(B[l]);
  v4f c, d; for (int i = 0; i < 4; ++i) { c[i] = C[l * 4 + i]; d[i] = sent; }
  unsigned old; unsigned long long sx;
  asm volatile(SETUP "v_mfma_f32_16x16x4_f32 %[d], %[a], %[b], %[c]\n" TEARDOWN
               : [d] "+v"(d), [old] "=&s"(old), [sx] "=&s"(sx) : [a] "v"(a), [b] "v"(b), [c] "v"(c), [m] "s"(m), [lo] "s"(lo), [hi] "s"(hi));
  for (int i = 0; i < 4; ++i) D[l * 4 + i] = d[i]; }

extern "C" __global__ void f32_32x32x2(ARGS) { PRE(1, 1)
  float a = __uint_as_float(A[l]), b = __uint_as_float(B[l]);
  v16f c, d; for (int i = 0; i < 16; ++i) { c[i] = C[l * 16 + i]; d[i] = sent; }
  unsigned old; unsigned long long sx;
  asm volatile(SETUP "v_mfma_f32_32x32x2_f32 %[d], %[a], %[b], %[c]\n" TEARDOWN
               : [d] "+v"(d), [old] "=&s"(old), [sx] "=&s"(sx) : [a] "v"(a), [b] "v"(b), [c] "v"(c), [m] "s"(m), [lo] "s"(lo), [hi] "s"(hi));
  for (int i = 0; i < 16; ++i) D[l * 16 + i] = d[i]; }

#define BF16_LOADS v4u a, b; v4f c, d; \
  for (int i = 0; i < 4; ++i) { a[i] = A[l * 4 + i]; b[i] = B[l * 4 + i]; c[i] = C[l * 4 + i]; d[i] = sent; } \
  unsigned old; unsigned long long sx;

extern "C" __global__ void bf16_16x16x32(ARGS) { PRE(4, 4) BF16_LOADS
  asm volatile(SETUP "v_mfma_f32_16x16x32_bf16 %[d], %[a], %[b], %[c]\n" TEARDOWN
               : [d] "+v"(d), [old] "=&s"(old), [sx] "=&s"(sx) : [a] "v"(a), [b] "v"(b), [c] "v"(c), [m] "s"(m), [lo] "s"(lo), [hi] "s"(hi));
  for (int i = 0; i < 4; ++i) D[l * 4 + i] = d[i]; }

// line 71: A from the AccVGPR file (a[4:7]), B from the ArchVGPR file (v[48:51]), C and D in AccVGPRs (a[0:3]):
// ACC = 01, ACC_CD = 1. Then B from AccVGPRs (a[8:11]), A, C and D in ArchVGPRs: ACC = 10, ACC_CD = 0.
#define ACC_OPS : [o0] "=v"(o0), [o1] "=v"(o1), [o2] "=v"(o2), [o3] "=v"(o3) \
    : [a0] "v"(a[0]), [a1] "v"(a[1]), [a2] "v"(a[2]), [a3] "v"(a[3]), [b0] "v"(b[0]), [b1] "v"(b[1]), [b2] "v"(b[2]), \
      [b3] "v"(b[3]), [c0] "v"(c[0]), [c1] "v"(c[1]), [c2] "v"(c[2]), [c3] "v"(c[3])
extern "C" __global__ void bf16_accA_accCD(ARGS) { PRE(4, 4) BF16_LOADS (void)old; (void)sx;
  float o0, o1, o2, o3;
  asm volatile(
    "v_accvgpr_write_b32 a4, %[a0]\n v_accvgpr_write_b32 a5, %[a1]\n v_accvgpr_write_b32 a6, %[a2]\n v_accvgpr_write_b32 a7, %[a3]\n"
    "v_mov_b32 v48, %[b0]\n v_mov_b32 v49, %[b1]\n v_mov_b32 v50, %[b2]\n v_mov_b32 v51, %[b3]\n"
    "v_accvgpr_write_b32 a0, %[c0]\n v_accvgpr_write_b32 a1, %[c1]\n v_accvgpr_write_b32 a2, %[c2]\n v_accvgpr_write_b32 a3, %[c3]\n s_nop 3\n"
    "v_mfma_f32_16x16x32_bf16 a[0:3], a[4:7], v[48:51], a[0:3]\n" WAIT
    "v_accvgpr_read_b32 %[o0], a0\n v_accvgpr_read_b32 %[o1], a1\n v_accvgpr_read_b32 %[o2], a2\n v_accvgpr_read_b32 %[o3], a3\n"
    ACC_OPS : "a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "v48", "v49", "v50", "v51");
  D[l * 4] = o0; D[l * 4 + 1] = o1; D[l * 4 + 2] = o2; D[l * 4 + 3] = o3; }
extern "C" __global__ void bf16_accB(ARGS) { PRE(4, 4) BF16_LOADS (void)old; (void)sx;
  float o0, o1, o2, o3;
  asm volatile(
    "v_mov_b32 v48, %[a0]\n v_mov_b32 v49, %[a1]\n v_mov_b32 v50, %[a2]\n v_mov_b32 v51, %[a3]\n"
    "v_accvgpr_write_b32 a8, %[b0]\n v_accvgpr_write_b32 a9, %[b1]\n v_accvgpr_write_b32 a10, %[b2]\n v_accvgpr_write_b32 a11, %[b3]\n"
    "v_mov_b32 v52, %[c0]\n v_mov_b32 v53, %[c1]\n v_mov_b32 v54, %[c2]\n v_mov_b32 v55, %[c3]\n s_nop 3\n"
    "v_mfma_f32_16x16x32_bf16 v[52:55], v[48:51], a[8:11], v[52:55]\n" WAIT
    "v_mov_b32 %[o0], v52\n v_mov_b32 %[o1], v53\n v_mov_b32 %[o2], v54\n v_mov_b32 %[o3], v55\n"
    ACC_OPS : "a8", "a9", "a10", "a11", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55");
  D[l * 4] = o0; D[l * 4 + 1] = o1; D[l * 4 + 2] = o2; D[l * 4 + 3] = o3; }

// line 78: fixed registers. A in v[42:45] (even, not aligned to 4), B in v[48:51], C/D in v[52:55]
extern "C" __global__ void bf16_A_v42(ARGS) { PRE(4, 4) BF16_LOADS (void)c;
  float o0, o1, o2, o3;
  asm volatile(
    "v_mov_b32 v42, %[a0]\n v_mov_b32 v43, %[a1]\n v_mov_b32 v44, %[a2]\n v_mov_b32 v45, %[a3]\n"
    "v_mov_b32 v48, %[b0]\n v_mov_b32 v49, %[b1]\n v_mov_b32 v50, %[b2]\n v_mov_b32 v51, %[b3]\n"
    "v_mov_b32 v52, %[c0]\n v_mov_b32 v53, %[c1]\n v_mov_b32 v54, %[c2]\n v_mov_b32 v55, %[c3]\n s_nop 3\n"
    "v_mfma_f32_16x16x32_bf16 v[52:55], v[42:45], v[48:51], v[52:55]\n" WAIT
    "v_mov_b32 %[o0], v52\n v_mov_b32 %[o1], v53\n v_mov_b32 %[o2], v54\n v_mov_b32 %[o3], v55\n"
    : [o0] "=v"(o0), [o1] "=v"(o1), [o2] "=v"(o2), [o3] "=v"(o3)
    : [a0] "v"(a[0]), [a1] "v"(a[1]), [a2] "v"(a[2]), [a3] "v"(a[3]), [b0] "v"(b[0]), [b1] "v"(b[1]), [b2] "v"(b[2]),
      [b3] "v"(b[3]), [c0] "v"(C[l * 4]), [c1] "v"(C[l * 4 + 1]), [c2] "v"(C[l * 4 + 2]), [c3] "v"(C[l * 4 + 3])
    : "v42", "v43", "v44", "v45", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55");
  D[l * 4] = o0; D[l * 4 + 1] = o1; D[l * 4 + 2] = o2; D[l * 4 + 3] = o3; }
// C/D in v[42:45] (even, not aligned to 4), A in v[48:51], B in v[52:55]
extern "C" __global__ void bf16_D_v42(ARGS) { PRE(4, 4) BF16_LOADS (void)c;
  float o0, o1, o2, o3;
  asm volatile(
    "v_mov_b32 v48, %[a0]\n v_mov_b32 v49, %[a1]\n v_mov_b32 v50, %[a2]\n v_mov_b32 v51, %[a3]\n"
    "v_mov_b32 v52, %[b0]\n v_mov_b32 v53, %[b1]\n v_mov_b32 v54, %[b2]\n v_mov_b32 v55, %[b3]\n"
    "v_mov_b32 v42, %[c0]\n v_mov_b32 v43, %[c1]\n v_mov_b32 v44, %[c2]\n v_mov_b32 v45, %[c3]\n s_nop 3\n"
    "v_mfma_f32_16x16x32_bf16 v[42:45], v[48:51], v[52:55], v[42:45]\n" WAIT
    "v_mov_b32 %[o0], v42\n v_mov_b32 %[o1], v43\n v_mov_b32 %[o2], v44\n v_mov_b32 %[o3], v45\n"
    : [o0] "=v"(o0), [o1] "=v"(o1), [o2] "=v"(o2), [o3] "=v"(o3)
    : [a0] "v"(a[0]), [a1] "v"(a[1]), [a2] "v"(a[2]), [a3] "v"(a[3]), [b0] "v"(b[0]), [b1] "v"(b[1]), [b2] "v"(b[2]),
      [b3] "v"(b[3]), [c0] "v"(C[l * 4]), [c1] "v"(C[l * 4 + 1]), [c2] "v"(C[l * 4 + 2]), [c3] "v"(C[l * 4 + 3])
    : "v42", "v43", "v44", "v45", "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55");
  D[l * 4] = o0; D[l * 4 + 1] = o1; D[l * 4 + 2] = o2; D[l * 4 + 3] = o3; }
// one-register A and B of the F32-input MFMA in odd VGPRs: A in v41, B in v43, C/D in v[44:47]
extern "C" __global__ void f32_A_v41(ARGS) { PRE(1, 1)
  float o0, o1, o2, o3;
  asm volatile(
    "v_mov_b32 v41, %[a]\n v_mov_b32 v43, %[b]\n"
    "v_mov_b32 v44, %[c0]\n v_mov_b32 v45, %[c1]\n v_mov_b32 v46, %[c2]\n v_mov_b32 v47, %[c3]\n s_nop 3\n"
    "v_mfma_f32_16x16x4_f32 v[44:47], v41, v43, v[44:47]\n" WAIT
    "v_mov_b32 %[o0], v44\n v_mov_b32 %[o1], v45\n v_mov_b32 %[o2], v46\n v_mov_b32 %[o3], v47\n"
    : [o0] "=v"(o0), [o1] "=v"(o1), [o2] "=v"(o2), [o3] "=v"(o3)
    : [a] "v"(A[l]), [b] "v"(B[l]), [c0] "v"(C[l * 4]), [c1] "v"(C[l * 4 + 1]), [c2] "v"(C[l * 4 + 2]), [c3] "v"(C[l * 4 + 3])
    : "v41", "v43", "v44", "v45", "v46", "v47");
  (void)sent; D[l * 4] = o0; D[l * 4 + 1] = o1; D[l * 4 + 2] = o2; D[l * 4 + 3] = o3; }

// line 98: F64 MFMA, neg:[na,nb,nc] in the BLGP bits; selected by `mode` (0..7: bit0 A, bit1 B, bit2 C)
#define F64K(NAME, NEG) extern "C" __global__ void NAME(ARGS) { PRE(2, 2) \
  double a = ((const double*)A)[l], b = ((const double*)B)[l]; \
  typedef double v4d __attribute__((ext_vector_type(4))); v4d d; \
  for (int i = 0; i < 4; ++i) d[i] = ((const double*)C)[l * 4 + i]; \
  asm volatile("v_mfma_f64_16x16x4_f64 %[d], %[a], %[b], %[d] neg:" NEG "\n" WAIT : [d] "+v"(d) : [a] "v"(a), [b] "v"(b)); \
  for (int i = 0; i < 4; ++i) ((double*)D)[l * 4 + i] = d[i]; }
F64K(f64_neg000, "[0,0,0]")
F64K(f64_neg100, "[1,0,0]")
F64K(f64_neg010, "[0,1,0]")
F64K(f64_neg001, "[0,0,1]")

// line 98: bit 63 of the 16x16x32 BF16 MFMA (opcode 53) -- "NEG[2]" in the VOP3P layout, BLGP[2] in Table 89
extern "C" __global__ void bf16_bit63(ARGS) { PRE(4, 4) BF16_LOADS (void)old; (void)sx;
  for (int i = 0; i < 4; ++i) d[i] = c[i];
  asm volatile("v_mfma_f32_16x16x32_bf16 %[d], %[a], %[b], %[d] blgp:4\n" WAIT : [d] "+v"(d) : [a] "v"(a), [b] "v"(b));
  for (int i = 0; i < 4; ++i) D[l * 4 + i] = d[i]; }

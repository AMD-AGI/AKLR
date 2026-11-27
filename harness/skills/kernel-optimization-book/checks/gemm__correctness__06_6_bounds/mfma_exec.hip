// EXEC probe: one wave of 64 lanes sets EXEC to a mask inside an inline-asm block, issues one MFMA (A = B = 1,
// C = 0, destination preset to a sentinel) and one v_mov_b32 (destination preset to a sentinel), restores EXEC,
// and every lane writes all its destination registers back. Prints one JSON line per (instruction, mask).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v16i __attribute__((ext_vector_type(16)));

#define SENT 0x7FBADBAD
#define MOVSENT 0x0BADF00D
#define NOPS "s_nop 15\n s_nop 15\n s_nop 15\n s_nop 15\n s_nop 15\n"

// DST: dst vector type, NDST its element count; OPT: operand vector type; ONE: operand dword holding ones
#define PROBE(NAME, INSN, DST, NDST, OPT, NOPS_OPS, ONE, MODS)                                                  \
  __global__ void NAME(uint64_t mask, int* out, int* mov) {                                               \
    int lane = threadIdx.x;                                                                               \
    DST d; for (int i = 0; i < NDST; ++i) d[i] = SENT;                                                    \
    OPT a, b; for (int i = 0; i < NOPS_OPS; ++i) { ((int*)&a)[i] = ONE; ((int*)&b)[i] = ONE; }            \
    int m = MOVSENT;                                                                                      \
    uint64_t saved;                                                                                       \
    asm volatile(                                                                                         \
        "s_mov_b64 %[sv], exec\n"                                                                         \
        "s_mov_b64 exec, %[mk]\n"                                                                         \
        NOPS                                                                                              \
        INSN " %[d], %[a], %[b], 0" MODS "\n"                                                             \
        "v_mov_b32 %[m], 1\n"                                                                             \
        NOPS                                                                                              \
        "s_mov_b64 exec, %[sv]\n"                                                                         \
        NOPS                                                                                              \
        : [d] "+v"(d), [m] "+v"(m), [sv] "=&s"(saved)                                                     \
        : [a] "v"(a), [b] "v"(b), [mk] "s"(mask));                                                        \
    for (int i = 0; i < NDST; ++i) out[lane * NDST + i] = d[i];                                           \
    mov[lane] = m;                                                                                        \
  }

#define PROBE_C(NAME, INSN, DST, NDST, OPT, NOPS_OPS, ONE, MODS)                                                  \
  __global__ void NAME(uint64_t mask, int* out, int* mov) {                                               \
    int lane = threadIdx.x;                                                                               \
    DST d; for (int i = 0; i < NDST; ++i) d[i] = SENT;                                                    \
    OPT a, b; for (int i = 0; i < NOPS_OPS; ++i) { ((int*)&a)[i] = ONE; ((int*)&b)[i] = ONE; }            \
    DST c; for (int i = 0; i < NDST; ++i) c[i] = 0;                                                      \
    int m = MOVSENT;                                                                                      \
    uint64_t saved;                                                                                       \
    asm volatile(                                                                                         \
        "s_mov_b64 %[sv], exec\n"                                                                         \
        "s_mov_b64 exec, %[mk]\n"                                                                         \
        NOPS                                                                                              \
        INSN " %[d], %[a], %[b], %[c]" MODS "\n"                                                             \
        "v_mov_b32 %[m], 1\n"                                                                             \
        NOPS                                                                                              \
        "s_mov_b64 exec, %[sv]\n"                                                                         \
        NOPS                                                                                              \
        : [d] "+v"(d), [m] "+v"(m), [sv] "=&s"(saved)                                                     \
        : [a] "v"(a), [b] "v"(b), [mk] "s"(mask), [c] "v"(c));                                                        \
    for (int i = 0; i < NDST; ++i) out[lane * NDST + i] = d[i];                                           \
    mov[lane] = m;                                                                                        \
  }

PROBE(k_bf16_16x16x32, "v_mfma_f32_16x16x32_bf16", v4i, 4, v4i, 4, 0x3F803F80, "")
PROBE(k_bf16_32x32x16, "v_mfma_f32_32x32x16_bf16", v16i, 16, v4i, 4, 0x3F803F80, "")
PROBE(k_f16_16x16x32, "v_mfma_f32_16x16x32_f16", v4i, 4, v4i, 4, 0x3C003C00, "")
PROBE(k_i8_16x16x64, "v_mfma_i32_16x16x64_i8", v4i, 4, v4i, 4, 0x01010101, "")
PROBE(k_fp8_16x16x128, "v_mfma_f32_16x16x128_f8f6f4", v4i, 4, v8i, 8, 0x38383838, "")
PROBE(k_f32_16x16x4, "v_mfma_f32_16x16x4_f32", v4i, 4, int, 1, 0x3F800000, "")
PROBE(k_f32_32x32x2, "v_mfma_f32_32x32x2_f32", v16i, 16, int, 1, 0x3F800000, "")

PROBE(k_fp8_32x32x64, "v_mfma_f32_32x32x64_f8f6f4", v16i, 16, v8i, 8, 0x38383838, "")
PROBE_C(k_bf16_16x16x32_creg, "v_mfma_f32_16x16x32_bf16", v4i, 4, v4i, 4, 0x3F803F80, "")
PROBE_C(k_f32_16x16x4_creg, "v_mfma_f32_16x16x4_f32", v4i, 4, int, 1, 0x3F800000, "")

// no asm: the compiler's own code for an MFMA under a divergent branch. The accumulator starts at 0 in every lane;
// only the lanes in the mask take the branch, which accumulates one MFMA into it. A lane outside the mask that comes
// out nonzero was written by the MFMA.
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x4 __attribute__((ext_vector_type(4)));
__global__ void k_if_bf16_16x16x32(uint64_t mask, int* out, int* mov) {
  int lane = threadIdx.x;
  bf16x8 a, b;
  for (int i = 0; i < 8; ++i) { a[i] = (__bf16)1.0f; b[i] = (__bf16)1.0f; }
  f32x4 acc = {0.f, 0.f, 0.f, 0.f};
  int m = MOVSENT;
  if ((mask >> lane) & 1) {
    acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, acc, 0, 0, 0);
    m = 1;
  }
  for (int i = 0; i < 4; ++i) out[lane * 4 + i] = acc[i] == 0.f ? SENT : __float_as_int(acc[i]);
  mov[lane] = m;
}

typedef void (*Kern)(uint64_t, int*, int*);

int main() {
  struct { const char* name; Kern k; int ndst; int full; bool is_int; } probes[] = {
      {"v_mfma_f32_16x16x32_bf16", k_bf16_16x16x32, 4, 32, false},
      {"v_mfma_f32_32x32x16_bf16", k_bf16_32x32x16, 16, 16, false},
      {"v_mfma_f32_16x16x32_f16", k_f16_16x16x32, 4, 32, false},
      {"v_mfma_i32_16x16x64_i8", k_i8_16x16x64, 4, 64, true},
      {"v_mfma_f32_16x16x128_f8f6f4 (fp8 e4m3)", k_fp8_16x16x128, 4, 128, false},
      {"v_mfma_f32_16x16x4_f32", k_f32_16x16x4, 4, 4, false},
      {"v_mfma_f32_32x32x2_f32", k_f32_32x32x2, 16, 2, false},
      {"v_mfma_f32_32x32x64_f8f6f4 (fp8 e4m3)", k_fp8_32x32x64, 16, 64, false},
      {"v_mfma_f32_16x16x32_bf16, C from a VGPR", k_bf16_16x16x32_creg, 4, 32, false},
      {"v_mfma_f32_16x16x4_f32, C from a VGPR", k_f32_16x16x4_creg, 4, 4, false},
      {"HIP builtin bf16 16x16x32 under a divergent if (compiler code)", k_if_bf16_16x16x32, 4, 32, false},
  };
  struct { const char* name; uint64_t mask; } masks[] = {
      {"all", ~0ull}, {"0x1", 1ull}, {"low32", 0xFFFFFFFFull}, {"high32", 0xFFFFFFFF00000000ull},
      {"0xFFFF0000FFFF0000", 0xFFFF0000FFFF0000ull}, {"0", 0ull}};
  int *dout, *dmov;
  (void)hipMalloc(&dout, 64 * 16 * sizeof(int));
  (void)hipMalloc(&dmov, 64 * sizeof(int));
  int out[64 * 16], mov[64];
  for (auto& p : probes) {
    for (auto& mk : masks) {
      (void)hipMemset(dout, 0, sizeof(out));
      hipLaunchKernelGGL(p.k, dim3(1), dim3(64), 0, 0, mk.mask, dout, dmov);
      if (hipDeviceSynchronize() != hipSuccess) { printf("{\"error\": \"launch %s\"}\n", p.name); return 1; }
      (void)hipMemcpy(out, dout, 64 * p.ndst * sizeof(int), hipMemcpyDeviceToHost);
      (void)hipMemcpy(mov, dmov, sizeof(mov), hipMemcpyDeviceToHost);
      int lanes_written = 0, full = 0, other = 0, mov_lanes = 0, active = __builtin_popcountll(mk.mask);
      int masked_written = 0, active_full_lanes = 0;
      for (int l = 0; l < 64; ++l) {
        bool on = (mk.mask >> l) & 1, any = false, all_full = true;
        for (int i = 0; i < p.ndst; ++i) {
          int v = out[l * p.ndst + i];
          float f; memcpy(&f, &v, 4);
          bool is_full = p.is_int ? v == p.full : f == (float)p.full;
          if (v != SENT) any = true;
          if (is_full) ++full; else if (v != SENT) ++other;
          if (!is_full) all_full = false;
        }
        lanes_written += any;
        if (any && !on) ++masked_written;
        if (on && all_full) ++active_full_lanes;
        mov_lanes += mov[l] == 1;
      }
      float sample; memcpy(&sample, &out[0], 4);
      printf("{\"insn\": \"%s\", \"mask\": \"%s\", \"active\": %d, \"lanes_written\": %d, \"masked_lanes_written\": %d, "
             "\"elements\": %d, \"elements_full\": %d, \"elements_other\": %d, \"active_lanes_full\": %d, "
             "\"mov_lanes\": %d, \"lane0_elem0\": %d, \"lane0_elem0_f\": \"%g\"}\n",
             p.name, mk.name, active, lanes_written, masked_written, 64 * p.ndst, full, other, active_full_lanes,
             mov_lanes, out[0], sample);
    }
  }
  return 0;
}

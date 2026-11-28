// OMOD probe: per lane, v_add with OMOD in VOP3 and SDWA (f32), VOP3 (f16, f64), after setting MODE (or not).
// argv: mode (hex, or "launch"), seed.  Prints: MODE <read-back>, then one line per op: <name> <64 results as hex>
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <random>

#define N 64
#define NOPS 9

__global__ void probe(const float* a, const float* b, const double* da, const double* db, const _Float16* ha,
                      const _Float16* hb, uint32_t* out, uint32_t mode, int set) {
  int l = threadIdx.x;
  float x = a[l], y = b[l];
  double dx = da[l], dy = db[l];
  _Float16 hx = ha[l], hy = hb[l];
  float r0, r1, r2, r3, r4, r5, r6;
  double d0;
  _Float16 h0;
  uint32_t seen;
  uint32_t m = __builtin_amdgcn_readfirstlane(mode);
  int s = __builtin_amdgcn_readfirstlane(set);
  // one asm block: MODE set, the ops, MODE read back, the launch MODE restored
  asm volatile(
      "s_getreg_b32 s20, hwreg(HW_REG_MODE)\n"
      "s_cmp_eq_u32 %[s], 0\n"
      "s_cbranch_scc1 1f\n"
      "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), %[m]\n"
      "s_nop 4\n"
      "1:\n"
      "v_add_f32_e64 %[r0], %[x], %[y]\n"
      "v_add_f32_e64 %[r1], %[x], %[y] mul:2\n"
      "v_add_f32_e64 %[r2], %[x], %[y] mul:4\n"
      "v_add_f32_e64 %[r3], %[x], %[y] div:2\n"
      "v_add_f32_sdwa %[r4], %[x], %[y] mul:2 dst_sel:DWORD dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:DWORD\n"
      "v_add_f32_sdwa %[r5], %[x], %[y] mul:4 dst_sel:DWORD dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:DWORD\n"
      "v_add_f32_sdwa %[r6], %[x], %[y] div:2 dst_sel:DWORD dst_unused:UNUSED_PRESERVE src0_sel:DWORD src1_sel:DWORD\n"
      "v_add_f16_e64 %[h0], %[hx], %[hy] mul:2\n"
      "v_add_f64 %[d0], %[dx], %[dy] mul:2\n"
      "s_getreg_b32 s21, hwreg(HW_REG_MODE)\n"
      "v_mov_b32 %[seen], s21\n"
      "s_setreg_b32 hwreg(HW_REG_MODE, 0, 10), s20\n"
      "s_nop 4\n"
      : [r0] "=&v"(r0), [r1] "=&v"(r1), [r2] "=&v"(r2), [r3] "=&v"(r3), [r4] "=&v"(r4), [r5] "=&v"(r5),
        [r6] "=&v"(r6), [h0] "=&v"(h0), [d0] "=&v"(d0), [seen] "=&v"(seen)
      : [x] "v"(x), [y] "v"(y), [hx] "v"(hx), [hy] "v"(hy), [dx] "v"(dx), [dy] "v"(dy), [m] "s"(m), [s] "s"(s)
      : "s20", "s21", "scc");
  float rs[7] = {r0, r1, r2, r3, r4, r5, r6};
  for (int k = 0; k < 7; ++k) out[k * N + l] = __float_as_uint(rs[k]);
  uint16_t hb16; __builtin_memcpy(&hb16, &h0, 2);
  out[7 * N + l] = hb16;
  // f64: keep the high word (the exponent moves there); the low word is compared on the host via hi only
  uint64_t d64; __builtin_memcpy(&d64, &d0, 8);
  out[8 * N + l] = (uint32_t)(d64 >> 32);
  out[NOPS * N + l] = seen;
}

int main(int argc, char** argv) {
  int set = strcmp(argv[1], "launch") != 0;
  uint32_t mode = set ? strtoul(argv[1], 0, 16) : 0;
  std::mt19937 gen(atoi(argv[2]));
  std::uniform_real_distribution<float> mag(-6.f, 6.f);
  std::uniform_int_distribution<int> sign(0, 1);
  float a[N], b[N]; double da[N], db[N]; _Float16 ha[N], hb[N];
  for (int i = 0; i < N; ++i) {
    a[i] = (sign(gen) ? -1 : 1) * powf(10.f, mag(gen));
    b[i] = (sign(gen) ? -1 : 1) * powf(10.f, mag(gen));
    da[i] = a[i]; db[i] = b[i];
    ha[i] = (_Float16)(a[i] / 1e6f * 100.f + (float)(i % 7)); hb[i] = (_Float16)(b[i] / 1e6f * 100.f + 0.25f);
  }
  float *ga, *gb; double *gda, *gdb; _Float16 *gha, *ghb; uint32_t* go;
  hipMalloc(&ga, sizeof a); hipMalloc(&gb, sizeof b); hipMalloc(&gda, sizeof da); hipMalloc(&gdb, sizeof db);
  hipMalloc(&gha, sizeof ha); hipMalloc(&ghb, sizeof hb); hipMalloc(&go, 4 * N * (NOPS + 1));
  hipMemcpy(ga, a, sizeof a, hipMemcpyHostToDevice); hipMemcpy(gb, b, sizeof b, hipMemcpyHostToDevice);
  hipMemcpy(gda, da, sizeof da, hipMemcpyHostToDevice); hipMemcpy(gdb, db, sizeof db, hipMemcpyHostToDevice);
  hipMemcpy(gha, ha, sizeof ha, hipMemcpyHostToDevice); hipMemcpy(ghb, hb, sizeof hb, hipMemcpyHostToDevice);
  probe<<<1, N>>>(ga, gb, gda, gdb, gha, ghb, go, mode, set);
  uint32_t out[N * (NOPS + 1)];
  if (hipMemcpy(out, go, sizeof out, hipMemcpyDeviceToHost) != hipSuccess) { printf("FAIL\n"); return 1; }
  printf("MODE %x\n", out[NOPS * N]);
  const char* names[NOPS] = {"f32_vop3_none", "f32_vop3_mul2", "f32_vop3_mul4", "f32_vop3_div2", "f32_sdwa_mul2",
                             "f32_sdwa_mul4", "f32_sdwa_div2", "f16_vop3_mul2", "f64_vop3_mul2_hi"};
  auto dump = [&](const char* name, const void* p, int bytes) {
    printf("%s", name);
    for (int i = 0; i < N; ++i) {
      uint64_t v = 0; memcpy(&v, (const char*)p + i * bytes, bytes); printf(" %llx", (unsigned long long)v);
    }
    printf("\n");
  };
  dump("IN_a", a, 4); dump("IN_b", b, 4); dump("IN_ha", ha, 2); dump("IN_hb", hb, 2); dump("IN_da", da, 8); dump("IN_db", db, 8);
  for (int k = 0; k < NOPS; ++k) {
    printf("%s", names[k]);
    for (int i = 0; i < N; ++i) printf(" %x", out[k * N + i]);
    printf("\n");
  }
  return 0;
}

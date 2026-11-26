// Hazard probe for attention/schedule_sync.md section 7 (lines 147, 154, 156, 159).
// Every arm computes D = A * B + C with one v_mfma_f32_16x16x32_bf16 per wave (two for the group arms) and stores
// the result; a launch is "stale" when any output differs bit for bit from the reference arm (compiler-only code,
// no inline asm, whose hazards LLVM sees). Inputs are small integers, so every value is exact in bf16 and f32.
//
// H* arms (line 147, hardware): one asm block writes B with v_cvt_pk_bf16_f32 then runs the MFMA reading it,
//   with 0, 1, 2 or 8 wait states between the last cvt and the MFMA; B's registers hold 1.0s before (the stale value).
//   *B variants put an independent MFMA in flight first (XDL busy).
// C* arms (line 147, compiler): the cvt is an inline-asm statement and the MFMA a builtin (C1), or both are
//   compiler-emitted from an f32 -> bf16 fptrunc (C2): LLVM places the wait states.
// R* arms (lines 154-159): a builtin MFMA accumulates in place (dst = srcC registers, old value = C), then inline-asm
//   v_cvt_pk_bf16_f32 reads the result. R0: no clamp; R1: a min(x, cap) on every element; R2: on one element per
//   4-element vector; G0: two MFMAs, clamp on one element of the first only (one anchor per group); G1: one anchor per
//   vector of the group. cap is a runtime argument (1e30), so the min never fires but cannot be folded.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef int i32x4 __attribute__((ext_vector_type(4)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

#define STALE "0x3f803f80"
#define PRE                                                                                                   \
  "v_mov_b32 v40, " STALE "\n v_mov_b32 v41, " STALE "\n v_mov_b32 v42, " STALE "\n v_mov_b32 v43, " STALE   \
  "\n s_nop 7\n s_nop 7\n"
#define CVT                                                                                                   \
  "v_cvt_pk_bf16_f32 v40, %[x0], %[x1]\n v_cvt_pk_bf16_f32 v41, %[x2], %[x3]\n"                               \
  "v_cvt_pk_bf16_f32 v42, %[x4], %[x5]\n v_cvt_pk_bf16_f32 v43, %[x6], %[x7]\n"
#define BUSY "v_mfma_f32_16x16x32_bf16 v[44:47], %[a], %[a], 0\n"
#define MFMA "v_mfma_f32_16x16x32_bf16 %[d], %[a], v[40:43], %[c]\n s_nop 7\n s_nop 7\n s_nop 7\n s_nop 7\n"

template <int ARM>
__global__ __launch_bounds__(256) void probe(const float* __restrict__ xb, const int* __restrict__ ab,
                                             const float* __restrict__ cb, float* __restrict__ out, float cap) {
  const int lane = threadIdx.x & 63;
  const int wave = blockIdx.x * (blockDim.x / 64) + threadIdx.x / 64;
  // A: 8 bf16 per lane (4 dwords), B: 8 f32 per lane to be packed, C: 4 f32 per lane; the same tile for every wave
  i32x4 a = *(const i32x4*)(ab + lane * 4);
  f32x8 x = *(const f32x8*)(xb + lane * 8);
  f32x4 c = *(const f32x4*)(cb + lane * 4);
  f32x4 d;
  float o[8];
  int no = 4;
  if constexpr (ARM <= 7) {
    // H arms: one asm block
#define HARM(N, BODY)                                                                                         \
  if constexpr (ARM == N) {                                                                                   \
    asm volatile(BODY : [d] "=&v"(d)                                                                          \
                 : [a] "v"(a), [c] "v"(c), [x0] "v"(x[0]), [x1] "v"(x[1]), [x2] "v"(x[2]), [x3] "v"(x[3]),    \
                   [x4] "v"(x[4]), [x5] "v"(x[5]), [x6] "v"(x[6]), [x7] "v"(x[7])                              \
                 : "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47");                                   \
  }
    HARM(0, PRE CVT MFMA)
    HARM(1, PRE CVT "s_nop 0\n" MFMA)
    HARM(2, PRE CVT "s_nop 1\n" MFMA)
    HARM(3, PRE CVT "s_nop 7\n" MFMA)
    HARM(4, PRE BUSY CVT MFMA)
    HARM(5, PRE BUSY CVT "s_nop 0\n" MFMA)
    HARM(6, PRE BUSY CVT "s_nop 1\n" MFMA)
    HARM(7, PRE BUSY CVT "s_nop 7\n" MFMA)
    for (int i = 0; i < 4; ++i) o[i] = d[i];
  } else if constexpr (ARM == 8 || ARM == 9) {
    // C1: inline-asm cvt, builtin MFMA. C2 (9): compiler fptrunc, builtin MFMA (also the reference for H and C)
    i32x4 b;
    if constexpr (ARM == 8) {
      for (int i = 0; i < 4; ++i) {
        int r;
        asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(x[2 * i]), "v"(x[2 * i + 1]));
        b[i] = r;
      }
    } else {
      bf16x8 bb = __builtin_convertvector(x, bf16x8);
      b = __builtin_bit_cast(i32x4, bb);
    }
    d = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b), c, 0,
                                                0, 0);
    for (int i = 0; i < 4; ++i) o[i] = d[i];
  } else if constexpr (ARM >= 18 && ARM <= 21) {
    // C3 (18), C4 (20: sched_barrier(0) then s_nop 1), C5 (21: s_nop 1 between two sched_barrier(0)): a loop of 4 MFMAs, each B packed by inline-asm cvt from values that depend on the previous MFMA, so
    // nothing independent is left to schedule between the last cvt and its MFMA; 19: the same with fptrunc (reference)
    f32x4 acc = c;
    for (int it = 0; it < 4; ++it) {
      float t = acc[it] * 0.0f;
      i32x4 b;
      if constexpr (ARM != 19) {
        for (int i = 0; i < 4; ++i) {
          int r;
          asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(r) : "v"(x[2 * i] + t), "v"(x[2 * i + 1] + t));
          b[i] = r;
        }
      } else {
        f32x8 xt = x + t;
        b = __builtin_bit_cast(i32x4, __builtin_convertvector(xt, bf16x8));
      }
      if constexpr (ARM == 20) {  // the page's fix: sched_barrier(0) + s_nop 1 before the MFMA
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_nop 1");
      }
      if constexpr (ARM == 21) {  // the nop fenced on both sides: s_nop 1 then sched_barrier(0) before the MFMA
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_nop 1");
        __builtin_amdgcn_sched_barrier(0);
      }
      acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a), __builtin_bit_cast(bf16x8, b),
                                                    acc, 0, 0, 0);
    }
    for (int i = 0; i < 4; ++i) o[i] = acc[i];
  } else if constexpr (ARM <= 17) {
    // R / G arms: the MFMA result read by inline asm (packed to bf16, unpacked back to f32 for the store)
    bf16x8 bx = __builtin_convertvector(x, bf16x8);
    f32x4 d0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(__builtin_bit_cast(bf16x8, a), bx, c, 0, 0, 0);
    f32x4 d1 = c;
    if constexpr (ARM >= 14) {
      f32x4 c1 = c + 1.0f;
      d1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(bx, __builtin_bit_cast(bf16x8, a), c1, 0, 0, 0);
      no = 8;
    }
    if constexpr (ARM == 11) {  // R1: every element
      for (int i = 0; i < 4; ++i) d0[i] = __builtin_fminf(d0[i], cap);
    } else if constexpr (ARM == 12) {  // R2: one element of the vector
      d0[0] = __builtin_fminf(d0[0], cap);
    } else if constexpr (ARM == 14) {  // G0: one anchor for the group, on the first vector
      d0[0] = __builtin_fminf(d0[0], cap);
    } else if constexpr (ARM == 15) {  // G1: one anchor per vector
      d0[0] = __builtin_fminf(d0[0], cap);
      d1[0] = __builtin_fminf(d1[0], cap);
    } else if constexpr (ARM == 16) {  // G2: every element of both
      for (int i = 0; i < 4; ++i) { d0[i] = __builtin_fminf(d0[i], cap); d1[i] = __builtin_fminf(d1[i], cap); }
    }
    if constexpr (ARM == 13 || ARM == 17) {  // reference: compiler-visible conversion, no inline asm
      for (int i = 0; i < 4; ++i) { o[i] = (float)(__bf16)d0[i]; o[4 + i] = (float)(__bf16)d1[i]; }
      if constexpr (ARM == 17) no = 8;
    } else {
      unsigned p[4];
      asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[0]) : "v"(d0[0]), "v"(d0[1]));
      asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[1]) : "v"(d0[2]), "v"(d0[3]));
      asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[2]) : "v"(d1[0]), "v"(d1[1]));
      asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(p[3]) : "v"(d1[2]), "v"(d1[3]));
      for (int i = 0; i < 4; ++i) {
        o[2 * i] = __builtin_bit_cast(float, p[i] << 16);
        o[2 * i + 1] = __builtin_bit_cast(float, p[i] & 0xffff0000u);
      }
    }
  }
  for (int i = 0; i < no; ++i) out[(size_t)wave * 512 + lane * 8 + i] = o[i];
}

typedef void (*kfn)(const float*, const int*, const float*, float*, float);
static kfn KS[] = {probe<0>,  probe<1>,  probe<2>,  probe<3>,  probe<4>,  probe<5>,
                   probe<6>,  probe<7>,  probe<8>,  probe<9>,  probe<10>, probe<11>,
                   probe<12>, probe<13>, probe<14>, probe<15>, probe<16>, probe<17>, probe<18>, probe<19>, probe<20>, probe<21>};
// reference arm per arm: H/C -> 9, R -> 13, G -> 17
static int REF(int arm) { return arm >= 18 ? 19 : arm <= 9 ? 9 : arm <= 13 ? 13 : 17; }

#define CK(e) do { hipError_t _e = (e); if (_e) { fprintf(stderr, "%s\n", hipGetErrorString(_e)); exit(1); } } while (0)

static unsigned short bf(float f) { unsigned u; memcpy(&u, &f, 4); return u >> 16; }

int main(int argc, char** argv) {
  // argv: launches threads_per_block blocks arms...
  int launches = atoi(argv[1]), tpb = atoi(argv[2]), blocks = atoi(argv[3]);
  int waves = blocks * tpb / 64;
  std::vector<float> x(64 * 8), c(64 * 4);
  std::vector<int> a(64 * 4);
  srand(1);
  for (auto& v : x) v = (float)(2 + rand() % 6);  // 2..7, never the stale 1.0
  for (auto& v : c) v = (float)(rand() % 50 + 1000);
  for (int i = 0; i < 64 * 4; ++i) a[i] = (int)(bf((float)(1 + rand() % 3)) | (bf((float)(1 + rand() % 3)) << 16));
  float *dx, *dc, *dout, *dref; int* da;
  size_t n = (size_t)waves * 512;
  CK(hipMalloc(&dx, x.size() * 4)); CK(hipMalloc(&dc, c.size() * 4)); CK(hipMalloc(&da, a.size() * 4));
  CK(hipMalloc(&dout, n * 4)); CK(hipMalloc(&dref, n * 4));
  CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(dc, c.data(), c.size() * 4, hipMemcpyHostToDevice));
  CK(hipMemcpy(da, a.data(), a.size() * 4, hipMemcpyHostToDevice));
  std::vector<float> out(n), ref(n);
  printf("{");
  for (int k = 4; k < argc; ++k) {
    int arm = atoi(argv[k]);
    CK(hipMemset(dref, 0, n * 4));
    hipLaunchKernelGGL(KS[REF(arm)], dim3(blocks), dim3(tpb), 0, 0, dx, da, dc, dref, 1e30f);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(ref.data(), dref, n * 4, hipMemcpyDeviceToHost));
    int stale_launches = 0; long stale_values = 0;
    int stored = (arm >= 14 && arm <= 17) ? 8 : 4;
    std::string per;
    for (int l = 0; l < launches; ++l) {
      CK(hipMemset(dout, 0, n * 4));
      hipLaunchKernelGGL(KS[arm], dim3(blocks), dim3(tpb), 0, 0, dx, da, dc, dout, 1e30f);
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(out.data(), dout, n * 4, hipMemcpyDeviceToHost));
      long bad = 0;
      for (size_t i = 0; i < n; ++i) bad += memcmp(&out[i], &ref[i], 4) != 0;
      per += (l ? "," : "") + std::to_string(bad);
      stale_values += bad; stale_launches += bad > 0;
    }
    printf("%s\"%d\": {\"stale_launches\": %d, \"stale_values\": %ld, \"values\": %ld, \"per_launch\": [%s]}",
           k > 4 ? ", " : "", arm, stale_launches, stale_values, (long)waves * 64 * stored * launches, per.c_str());
  }
  printf("}\n");
  return 0;
}

#include <hip/hip_runtime.h>
#include <stdint.h>
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef float f2 __attribute__((ext_vector_type(2)));
typedef __bf16 bf2 __attribute__((ext_vector_type(2)));
__device__ inline unsigned cvtpk(float x, float y) { f2 v = {x, y}; return __builtin_bit_cast(unsigned, __builtin_convertvector(v, bf2)); }
#define LANE (threadIdx.x)
#define GID (blockIdx.x * blockDim.x + threadIdx.x)

// SRC0 written by cvt, swap at once (one asm block: no hazard recognizer)
extern "C" __global__ void src0_nowait(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned s0, d = c[g];
  asm volatile("v_cvt_pk_bf16_f32 %0, %2, %3\n\tv_permlane16_swap_b32 %1, %0" : "=&v"(s0), "+v"(d) : "v"(a[g]), "v"(b[g]));
  o[2*g] = d; o[2*g+1] = s0;
}
extern "C" __global__ void src0_wait2(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned s0, d = c[g];
  asm volatile("v_cvt_pk_bf16_f32 %0, %2, %3\n\ts_nop 1\n\tv_permlane16_swap_b32 %1, %0" : "=&v"(s0), "+v"(d) : "v"(a[g]), "v"(b[g]));
  o[2*g] = d; o[2*g+1] = s0;
}
extern "C" __global__ void src0_wait5(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned s0, d = c[g];
  asm volatile("v_cvt_pk_bf16_f32 %0, %2, %3\n\ts_nop 4\n\tv_permlane16_swap_b32 %1, %0" : "=&v"(s0), "+v"(d) : "v"(a[g]), "v"(b[g]));
  o[2*g] = d; o[2*g+1] = s0;
}
// VDST written by cvt, swap at once
extern "C" __global__ void vdst_nowait(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned d, s0 = c[g];
  asm volatile("v_cvt_pk_bf16_f32 %0, %2, %3\n\tv_permlane16_swap_b32 %0, %1" : "=&v"(d), "+v"(s0) : "v"(a[g]), "v"(b[g]));
  o[2*g] = d; o[2*g+1] = s0;
}
extern "C" __global__ void vdst_wait2(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned d, s0 = c[g];
  asm volatile("v_cvt_pk_bf16_f32 %0, %2, %3\n\ts_nop 1\n\tv_permlane16_swap_b32 %0, %1" : "=&v"(d), "+v"(s0) : "v"(a[g]), "v"(b[g]));
  o[2*g] = d; o[2*g+1] = s0;
}
extern "C" __global__ void vdst_wait5(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned d, s0 = c[g];
  asm volatile("v_cvt_pk_bf16_f32 %0, %2, %3\n\ts_nop 4\n\tv_permlane16_swap_b32 %0, %1" : "=&v"(d), "+v"(s0) : "v"(a[g]), "v"(b[g]));
  o[2*g] = d; o[2*g+1] = s0;
}
// result read by a VALU right after the swap, after a safe wait before it
extern "C" __global__ void read_after_nowait(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned s0, d = c[g], r0, r1;
  asm volatile("v_cvt_pk_bf16_f32 %0, %4, %5\n\ts_nop 4\n\tv_permlane16_swap_b32 %1, %0\n\tv_mov_b32 %2, %1\n\tv_mov_b32 %3, %0"
               : "=&v"(s0), "+v"(d), "=&v"(r0), "=&v"(r1) : "v"(a[g]), "v"(b[g]));
  o[2*g] = r0; o[2*g+1] = r1;
}
// compiled HIP: the compiler's cvt, then a separate asm swap
extern "C" __global__ void hip_asm_swap(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned d = c[g];
  unsigned s0 = cvtpk(a[g], b[g]);
  asm volatile("v_permlane16_swap_b32 %0, %1" : "+v"(d), "+v"(s0));
  o[2*g] = d; o[2*g+1] = s0;
}
extern "C" __global__ void hip_asm_swap_vdst(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned s0 = c[g];
  unsigned d = cvtpk(a[g], b[g]);
  asm volatile("v_permlane16_swap_b32 %0, %1" : "+v"(d), "+v"(s0));
  o[2*g] = d; o[2*g+1] = s0;
}
// compiled HIP: the intrinsic
extern "C" __global__ void hip_intrinsic(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned d = c[g];
  unsigned s0 = cvtpk(a[g], b[g]);
  u2 r = __builtin_amdgcn_permlane16_swap(d, s0, false, false);
  o[2*g] = r.x; o[2*g+1] = r.y;
}
extern "C" __global__ void hip_intrinsic_vdst(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; unsigned s0 = c[g];
  unsigned d = cvtpk(a[g], b[g]);
  u2 r = __builtin_amdgcn_permlane16_swap(d, s0, false, false);
  o[2*g] = r.x; o[2*g+1] = r.y;
}

// ---- issue order (line 159): 8 packed pairs per lane, cvt -> swap -> store
#define NP 8
#define LOADS float x[2*NP], y[2*NP]; _Pragma("unroll") for (int i = 0; i < 2*NP; ++i) { x[i] = a[g*2*NP+i]; y[i] = b[g*2*NP+i]; }
extern "C" __global__ void order_inter_nop(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; LOADS
  _Pragma("unroll") for (int i = 0; i < NP; ++i) {
    unsigned s0 = cvtpk(x[2*i], x[2*i+1]), d = cvtpk(y[2*i], y[2*i+1]);
    asm volatile("s_nop 1");
    u2 r = __builtin_amdgcn_permlane16_swap(d, s0, false, false);
    o[g*2*NP+2*i] = r.x; o[g*2*NP+2*i+1] = r.y;
  }
}
extern "C" __global__ void order_inter(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; LOADS
  _Pragma("unroll") for (int i = 0; i < NP; ++i) {
    unsigned s0 = cvtpk(x[2*i], x[2*i+1]), d = cvtpk(y[2*i], y[2*i+1]);
    u2 r = __builtin_amdgcn_permlane16_swap(d, s0, false, false);
    o[g*2*NP+2*i] = r.x; o[g*2*NP+2*i+1] = r.y;
  }
}
extern "C" __global__ void order_phase_nop(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; LOADS
  u2 r[NP];
  _Pragma("unroll") for (int i = 0; i < NP; ++i) {
    unsigned s0 = cvtpk(x[2*i], x[2*i+1]), d = cvtpk(y[2*i], y[2*i+1]);
    asm volatile("s_nop 1");
    r[i] = __builtin_amdgcn_permlane16_swap(d, s0, false, false);
  }
  _Pragma("unroll") for (int i = 0; i < NP; ++i) { o[g*2*NP+2*i] = r[i].x; o[g*2*NP+2*i+1] = r[i].y; }
}
extern "C" __global__ void order_phase(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; LOADS
  u2 r[NP];
  _Pragma("unroll") for (int i = 0; i < NP; ++i) {
    unsigned s0 = cvtpk(x[2*i], x[2*i+1]), d = cvtpk(y[2*i], y[2*i+1]);
    r[i] = __builtin_amdgcn_permlane16_swap(d, s0, false, false);
  }
  _Pragma("unroll") for (int i = 0; i < NP; ++i) { o[g*2*NP+2*i] = r[i].x; o[g*2*NP+2*i+1] = r[i].y; }
}
// the same with inline-asm swaps (what the hazard recognizer cannot see)
extern "C" __global__ void order_inter_asm(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; LOADS
  _Pragma("unroll") for (int i = 0; i < NP; ++i) {
    unsigned s0 = cvtpk(x[2*i], x[2*i+1]), d = cvtpk(y[2*i], y[2*i+1]);
    asm volatile("v_permlane16_swap_b32 %0, %1" : "+v"(d), "+v"(s0));
    o[g*2*NP+2*i] = d; o[g*2*NP+2*i+1] = s0;
  }
}
extern "C" __global__ void order_phase_asm(const float* a, const float* b, const unsigned* c, unsigned* o) {
  unsigned g = GID; LOADS
  unsigned dd[NP], ss[NP];
  _Pragma("unroll") for (int i = 0; i < NP; ++i) {
    unsigned s0 = cvtpk(x[2*i], x[2*i+1]), d = cvtpk(y[2*i], y[2*i+1]);
    asm volatile("v_permlane16_swap_b32 %0, %1" : "+v"(d), "+v"(s0));
    dd[i] = d; ss[i] = s0;
  }
  _Pragma("unroll") for (int i = 0; i < NP; ++i) { o[g*2*NP+2*i] = dd[i]; o[g*2*NP+2*i+1] = ss[i]; }
}

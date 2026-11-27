// Probe kernels for gemm/correctness.md section 3: an fp32 split-K reduction with an arrival fold.
// Workgroup b = s * T + t (split-major): XCD = b % 8, so all splits of a tile share one XCD iff T % 8 == 0.
// Each of 256 lanes computes partial[t][s][lane] = sum_k x[(s*T+t)][k][lane] * w[s][k], stores it to the
// workspace, the workgroup bumps the tile's counter (relaxed, agent scope), and the last arriver sums the S
// partials in split order. Knobs (template): STORE_SC partial stores with sc0 sc1, VMCNT s_waitcnt vmcnt(0) before
// the counter, LOAD_SC fold loads with sc0 sc1. fold_nowait: split 0 folds right after its own store without
// waiting for anyone (it reads whatever the slots hold: the previous call's partials when it is early); `spin`
// s_sleep(2)s before its loads set how often it is early.
#include <hip/hip_runtime.h>

__device__ __forceinline__ void st(float* p, float v, bool sc) {
  if (sc) asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(p), "v"(v) : "memory");
  else    asm volatile("global_store_dword %0, %1, off" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ float ld(const float* p, bool sc) {
  float v;
  if (sc) asm volatile("global_load_dword %0, %1, off sc0 sc1\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  else    asm volatile("global_load_dword %0, %1, off\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(p) : "memory");
  return v;
}
__device__ __forceinline__ unsigned xcc() {
  unsigned v; asm volatile("s_getreg_b32 %0, hwreg(HW_REG_XCC_ID)" : "=s"(v)); return v & 0xf;
}

template <bool STORE_SC, bool VMCNT, bool LOAD_SC>
__device__ void fold(const float* x, const float* w, float* part, unsigned* counter, float* out, unsigned* xlog,
                     int T, int S, int KC, int spin) {
  __shared__ int last;
  const int b = blockIdx.x, s = b / T, t = b % T, l = threadIdx.x;
  const float* xs = x + (size_t)b * KC * 256;
  float acc = 0.f;
  for (int k = 0; k < KC; ++k) acc += xs[k * 256 + l] * w[s * KC + k];
  st(part + ((size_t)t * S + s) * 256 + l, acc, STORE_SC);
  if (VMCNT) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  if (l == 0) {
    xlog[b] = xcc();
    unsigned old = __hip_atomic_fetch_add(counter + t, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    int me = old == (unsigned)(S - 1);
    if (me) __hip_atomic_store(counter + t, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    last = me;
  }
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  if (last) {
    float sum = 0.f;
    for (int j = 0; j < S; ++j) sum += ld(part + ((size_t)t * S + j) * 256 + l, LOAD_SC);
    out[(size_t)t * 256 + l] = sum;
  }
}

#define K(name, a, b, c) extern "C" __global__ __launch_bounds__(256) void name(const float* x, const float* w, \
  float* part, unsigned* counter, float* out, unsigned* xlog, int T, int S, int KC, int spin) { fold<a, b, c>(x, w, part, counter, out, xlog, T, S, KC, spin); }
K(fold_clean, true, true, true)
K(fold_no_store_sc, false, true, true)
K(fold_no_vmcnt, true, false, true)
K(fold_no_load_sc, true, true, false)

extern "C" __global__ __launch_bounds__(256) void fold_nowait(const float* x, const float* w, float* part,
    unsigned* counter, float* out, unsigned* xlog, int T, int S, int KC, int spin) {
  const int b = blockIdx.x, s = b / T, t = b % T, l = threadIdx.x;
  const float* xs = x + (size_t)b * KC * 256;
  float acc = 0.f;
  for (int k = 0; k < KC; ++k) acc += xs[k * 256 + l] * w[s * KC + k];
  st(part + ((size_t)t * S + s) * 256 + l, acc, true);
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (l == 0) xlog[b] = xcc();
  if (s == 0) {
    for (int i = 0; i < spin; ++i) __builtin_amdgcn_s_sleep(2);  // the folder waits a fixed time, not for its partners
    float sum = 0.f;
    for (int j = 0; j < S; ++j) sum += ld(part + ((size_t)t * S + j) * 256 + l, true);
    out[(size_t)t * 256 + l] = sum;
  }
}

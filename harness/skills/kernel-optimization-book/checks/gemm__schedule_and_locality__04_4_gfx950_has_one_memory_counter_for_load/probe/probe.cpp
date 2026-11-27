// One wave per workgroup times, with s_memtime (shader clock), how long an s_waitcnt vmcnt(N) waits when global
// stores are in flight. All memory ops are inline asm, so the waits are exactly the hand-written ones.
// usage: probe <launches> <blocks>   prints "mode S median_cycles p10 p90" per arm
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("hip error %s line %d\n", hipGetErrorString(e), __LINE__); exit(1);} } while (0)

typedef float f4 __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void st16(float* p, float v) {
  f4 d = {v, v, v, v};
  asm volatile("global_store_dwordx4 %0, %1, off" :: "v"(p), "v"(d) : "memory");
}
__device__ __forceinline__ float ld4(const float* p) {
  float r;
  asm volatile("global_load_dword %0, %1, off" : "=v"(r) : "v"(p) : "memory");
  return r;
}
template <int N> __device__ __forceinline__ void wait_vm() { asm volatile("s_waitcnt vmcnt(%0)" :: "n"(N) : "memory"); }
__device__ __forceinline__ unsigned long long clk() { return __builtin_amdgcn_s_memtime(); }

// mode 0: S stores, s_waitcnt vmcnt(0)                     (how long the stores take to drain)
// mode 1: S stores, no wait                                (issue only)
// mode 2: 1 load, S stores, s_waitcnt vmcnt(S)             (wait for the load only, stores issued after it)
// mode 3: S stores, 1 load, s_waitcnt vmcnt(0)             (wait for a load issued after S stores)
// mode 4: 1 load, s_waitcnt vmcnt(0)                       (the load alone)
// mode 5: 16 steps of {load, vmcnt(0), use}, S/16 stores dripped into each step before its load
// mode 6: 16 steps of {load, vmcnt(0), use}, the same S stores all after the loop (no wait)
template <int MODE, int S>
__global__ __launch_bounds__(64) void probe(float* out, const float* in, unsigned long long* cyc) {
  const int lane = threadIdx.x, b = blockIdx.x;
  // each wave stores to its own 1 MiB window (64 lanes x 16 B = 1 KiB per store, distinct lines)
  float* so = out + (size_t)b * (1 << 18) + lane * 4;
  const float* li = in + (size_t)b * (1 << 14) + lane;
  float acc = 0.f;
  __builtin_amdgcn_s_waitcnt(0);
  __builtin_amdgcn_s_barrier();
  unsigned long long t0 = clk();
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  if constexpr (MODE == 0) {
#pragma unroll
    for (int i = 0; i < S; ++i) st16(so + i * 256, 1.f);
    wait_vm<0>();
  } else if constexpr (MODE == 1) {
#pragma unroll
    for (int i = 0; i < S; ++i) st16(so + i * 256, 1.f);
  } else if constexpr (MODE == 2) {
    float v = ld4(li);
#pragma unroll
    for (int i = 0; i < S; ++i) st16(so + i * 256, 1.f);
    wait_vm<S>();
    acc += v;
  } else if constexpr (MODE == 3) {
#pragma unroll
    for (int i = 0; i < S; ++i) st16(so + i * 256, 1.f);
    float v = ld4(li);
    wait_vm<0>();
    acc += v;
  } else if constexpr (MODE == 4) {
    float v = ld4(li);
    wait_vm<0>();
    acc += v;
  } else if constexpr (MODE == 5) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int i = 0; i < S / 16; ++i) st16(so + (k * (S / 16) + i) * 256, acc);
      float v = ld4(li + k * 64);
      wait_vm<0>();
      acc = acc * 1.0001f + v;
    }
  } else if constexpr (MODE == 6) {
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      float v = ld4(li + k * 64);
      wait_vm<0>();
      acc = acc * 1.0001f + v;
    }
#pragma unroll
    for (int i = 0; i < S; ++i) st16(so + i * 256, acc);
  }
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  unsigned long long t1 = clk();
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  if (lane == 0) cyc[b] = t1 - t0;
  if (acc == 12345.f) out[0] = acc;  // keeps the loads live
}

struct Arm { int mode, s; void (*k)(float*, const float*, unsigned long long*); };
#define A(m, s) {m, s, probe<m, s>}
static Arm ARMS[] = {
  A(0, 1), A(0, 4), A(0, 16), A(0, 32), A(0, 48),
  A(1, 1), A(1, 4), A(1, 16), A(1, 32), A(1, 48),
  A(2, 1), A(2, 4), A(2, 16), A(2, 32), A(2, 48),
  A(3, 1), A(3, 4), A(3, 16), A(3, 32), A(3, 48),
  A(4, 0),
  A(5, 16), A(5, 64), A(6, 16), A(6, 64),
  A(3, 16),  // the same arm again: the control
};

// prints, for every round and arm (arms run in a shuffled order each round), the median over the waves of a launch:
// "round arm_index mode S median_cycles"
int main(int argc, char** argv) {
  int rounds = argc > 1 ? atoi(argv[1]) : 16, blocks = argc > 2 ? atoi(argv[2]) : 256;
  float *out, *in; unsigned long long* cyc;
  CHECK(hipMalloc(&out, (size_t)blocks * (1 << 18) * 4));
  CHECK(hipMalloc(&in, (size_t)blocks * (1 << 14) * 4));
  CHECK(hipMemset(in, 0, (size_t)blocks * (1 << 14) * 4));
  CHECK(hipMalloc(&cyc, blocks * 8));
  std::vector<unsigned long long> h(blocks);
  const int n = sizeof(ARMS) / sizeof(ARMS[0]);
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::mt19937 rng(1234);
  for (int r = -1; r < rounds; ++r) {  // round -1 warms up
    std::shuffle(order.begin(), order.end(), rng);
    for (int i : order) {
      Arm& a = ARMS[i];
      a.k<<<blocks, 64>>>(out, in, cyc);
      CHECK(hipDeviceSynchronize());
      CHECK(hipMemcpy(h.data(), cyc, blocks * 8, hipMemcpyDeviceToHost));
      std::sort(h.begin(), h.end());
      if (r >= 0) printf("%d %d %d %d %llu\n", r, i, a.mode, a.s, h[blocks / 2]);
    }
  }
  return 0;
}

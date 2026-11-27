#include <hip/hip_runtime.h>
// Race: wave 0 of each 128-thread block stores NSTORE dwords per lane, then s_barrier (with or without
// s_waitcnt vmcnt(0) before it); wave 1 passes the barrier and reads the last line wave 0 wrote.
#define NSTORE 16
template <int WAIT>
__device__ void race_global(unsigned* buf, unsigned* stale, unsigned magic) {
  int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  unsigned* mine = buf + (size_t)blockIdx.x * NSTORE * 64 * 16;
  if (wave == 0) {
#pragma unroll
    for (int i = 0; i < NSTORE; ++i)
      __builtin_nontemporal_store(magic, mine + (i * 64 + lane) * 16);
    if (WAIT) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    asm volatile("s_barrier" ::: "memory");
  } else {
    asm volatile("s_barrier" ::: "memory");
    unsigned v = __hip_atomic_load(mine + ((NSTORE - 1) * 64 + lane) * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (v != magic) atomicAdd(stale, 1u);
  }
}
extern "C" __global__ void __launch_bounds__(128) race_nowait(unsigned* b, unsigned* s, unsigned m) { race_global<0>(b, s, m); }
extern "C" __global__ void __launch_bounds__(128) race_wait(unsigned* b, unsigned* s, unsigned m) { race_global<1>(b, s, m); }

// Same with LDS: ds_write then s_barrier (with or without s_waitcnt lgkmcnt(0)); wave 1 reads after.
template <int WAIT>
__device__ void race_lds(unsigned* stale, unsigned magic) {
  __shared__ unsigned lds[NSTORE * 64];
  int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  if (wave == 0) {
#pragma unroll
    for (int i = 0; i < NSTORE; ++i) {
      unsigned addr = (unsigned)(size_t)&lds[i * 64 + lane];
      asm volatile("ds_write_b32 %0, %1" :: "v"(addr), "v"(magic) : "memory");
    }
    if (WAIT) asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    asm volatile("s_barrier" ::: "memory");
  } else {
    asm volatile("s_barrier" ::: "memory");
    unsigned v, addr = (unsigned)(size_t)&lds[(NSTORE - 1) * 64 + lane];
    asm volatile("ds_read_b32 %0, %1\n s_waitcnt lgkmcnt(0)" : "=v"(v) : "v"(addr) : "memory");
    if (v != magic) atomicAdd(stale, 1u);
  }
}
extern "C" __global__ void __launch_bounds__(128) lds_nowait(unsigned* s, unsigned m) { race_lds<0>(s, m); }
extern "C" __global__ void __launch_bounds__(128) lds_wait(unsigned* s, unsigned m) { race_lds<1>(s, m); }

// Terminated waves: 4 waves; waves 1..3 sleep SLEEPS x s_sleep 127 (~8128 clk each) and exit without a barrier;
// wave 0 hits s_barrier at once and records how long it stood there (s_memrealtime, 100 MHz).
extern "C" __global__ void __launch_bounds__(256) early_exit(unsigned long long* out, int sleeps) {
  int wave = threadIdx.x >> 6;
  if (wave != 0) {
    for (int i = 0; i < sleeps; ++i) asm volatile("s_sleep 127" ::: "memory");
    return;
  }
  unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory");
  unsigned long long t1 = __builtin_amdgcn_s_memrealtime();
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  if (threadIdx.x == 0) out[blockIdx.x] = t1 - t0;
}

// Counters: wave 0 issues NSTORE global loads of lines not in any cache, then s_barrier without / with
// s_waitcnt vmcnt(0); wave 1 records how long it stands at the barrier. A barrier that waited for vmcnt would hold
// wave 1 for the loads' latency in both arms.
template <int WAIT>
__device__ void load_barrier(const unsigned* src, unsigned* sink, unsigned long long* out) {
  int lane = threadIdx.x & 63, wave = threadIdx.x >> 6;
  if (wave == 0) {
    const unsigned* mine = src + (size_t)blockIdx.x * NSTORE * 64 * 16;
    unsigned v[NSTORE];
#pragma unroll
    for (int i = 0; i < NSTORE; ++i) v[i] = __builtin_nontemporal_load(mine + (i * 64 + lane) * 16);
    if (WAIT) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    asm volatile("s_barrier" ::: "memory");
    unsigned acc = 0;
#pragma unroll
    for (int i = 0; i < NSTORE; ++i) acc += v[i];
    if (acc == 0x12345678u) sink[0] = acc;
  } else {
    unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    asm volatile("s_waitcnt lgkmcnt(0)\n s_barrier" ::: "memory");
    unsigned long long t1 = __builtin_amdgcn_s_memrealtime();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    if (lane == 0) out[blockIdx.x] = t1 - t0;
  }
}
extern "C" __global__ void __launch_bounds__(128) load_nowait(const unsigned* s, unsigned* k, unsigned long long* o) { load_barrier<0>(s, k, o); }
extern "C" __global__ void __launch_bounds__(128) load_wait(const unsigned* s, unsigned* k, unsigned long long* o) { load_barrier<1>(s, k, o); }

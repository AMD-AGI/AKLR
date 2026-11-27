// Probe kernels for gemm/correctness.md section 4 (waits, barriers and the scheduler).
#include <hip/hip_runtime.h>
#include <stdint.h>

// ---- vmcnt order (lines 115, 118) --------------------------------------------------------------------------------
// Each of 4 waves owns 16 LDS slots of 64 dwords. Per iteration: fill the slots with a sentinel, issue 16
// global_load_lds_dword (one per slot, in slot order; slot i reads the cold buffer if bit i of coldmask is set, a
// fresh 256-byte line far in a 1 GiB buffer, else the hot 4 KiB buffer), wait vmcnt(K), then read every slot and
// count sentinels per slot. Everything the compiler could reorder is inline asm, so it adds no waits of its own.
#define NSLOT 16
__device__ __forceinline__ uint32_t hsh(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; x ^= x >> 16; return x; }

template <int K>
__device__ void dma_order(const uint32_t* hot, const uint32_t* cold, uint32_t cold_lines, uint32_t coldmask,
                          uint32_t seed, uint32_t iters, unsigned long long* bad) {
  __shared__ uint32_t lds[4][NSLOT][64];
  const int w = threadIdx.x / 64, l = threadIdx.x % 64;
  uint32_t mybad[NSLOT];
  for (int i = 0; i < NSLOT; ++i) mybad[i] = 0;
  for (uint32_t it = 0; it < iters; ++it) {
    for (int i = 0; i < NSLOT; ++i) lds[w][i][l] = 0xDEADBEEFu;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
    for (int i = 0; i < NSLOT; ++i) {
      const uint32_t* src;
      if (coldmask >> i & 1) {
        uint32_t line = hsh(seed * 2654435761u ^ (blockIdx.x * 4 + w) * 97u ^ it * 131u ^ i) % cold_lines;
        src = cold + (size_t)line * 64 + l;
      } else {
        src = hot + ((blockIdx.x * 4 + w + i) % 16) * 64 + l;
      }
      uint32_t m0 = (uint32_t)(uintptr_t)&lds[w][i][0];
      m0 = __builtin_amdgcn_readfirstlane(m0);
      asm volatile("s_mov_b32 m0, %1\n\tglobal_load_lds_dword %0, off" :: "v"(src), "s"(m0) : "memory");
    }
    asm volatile("s_waitcnt vmcnt(%0)" :: "n"(K) : "memory");
#pragma unroll
    for (int i = 0; i < NSLOT; ++i) {
      uint32_t v;
      asm volatile("ds_read_b32 %0, %1\n\ts_waitcnt lgkmcnt(0)" : "=v"(v) : "v"((uint32_t)(uintptr_t)&lds[w][i][l]) : "memory");
      mybad[i] += v == 0xDEADBEEFu;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  }
  for (int i = 0; i < NSLOT; ++i) if (mybad[i]) atomicAdd(bad + i, (unsigned long long)mybad[i]);
}
#define DK(K) extern "C" __global__ __launch_bounds__(256) void dma_order_##K(const uint32_t* hot, const uint32_t* cold, \
  uint32_t cl, uint32_t cm, uint32_t seed, uint32_t iters, unsigned long long* bad) { dma_order<K>(hot, cold, cl, cm, seed, iters, bad); }
DK(0) DK(1) DK(2) DK(3) DK(4) DK(5) DK(6) DK(7) DK(8) DK(9) DK(10) DK(11) DK(12) DK(13) DK(14) DK(15)

// ---- poll loops (line 153) ---------------------------------------------------------------------------------------
// Block 1 waits `delay` ticks of s_memrealtime (100 MHz) and raises the flag; block 0 polls it at most 2^20 times.
// res[0] = 1 if block 0 saw the flag, res[1] = polls made.
__device__ __forceinline__ void raise_after(int* flag, uint32_t delay) {
  uint64_t t0 = __builtin_amdgcn_s_memrealtime();
  while (__builtin_amdgcn_s_memrealtime() - t0 < delay) __builtin_amdgcn_s_sleep(1);
  __hip_atomic_store(flag, 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc_of(int* p) {
  return __builtin_amdgcn_make_buffer_rsrc(p, (short)0, 64, 0x00020000);
}
#define POLL(name, AUX, BODY) extern "C" __global__ void poll_##name(int* flag, uint32_t delay, int* res) { \
  if (blockIdx.x == 1) { if (threadIdx.x == 0) raise_after(flag, delay); return; }                       \
  if (threadIdx.x != 0) return;                                                                         \
  __amdgpu_buffer_rsrc_t r = rsrc_of(flag); int n = 0;                                                  \
  while (__builtin_amdgcn_raw_buffer_load_b32(r, 0, 0, AUX) == 0 && ++n < (1 << 20)) { BODY; }          \
  res[0] = __builtin_amdgcn_raw_buffer_load_b32(r, 0, 0, 17) != 0; res[1] = n; }
POLL(aux0, 0, )
POLL(sc0, 1, )
POLL(nt, 2, )
POLL(sc1, 16, )
POLL(sc0sc1, 17, )
POLL(sc0ntsc1, 19, )
POLL(bit31, (int)0x80000000, )
POLL(bit31_sc0sc1, (int)0x80000011, )
POLL(sleep1, 17, __builtin_amdgcn_s_sleep(1))
POLL(sleep0, 17, __builtin_amdgcn_s_sleep(0))
POLL(waitcnt0, 17, __builtin_amdgcn_s_waitcnt(0))
extern "C" __global__ void poll_atomic(int* flag, uint32_t delay, int* res) {
  if (blockIdx.x == 1) { if (threadIdx.x == 0) raise_after(flag, delay); return; }
  if (threadIdx.x != 0) return;
  int n = 0;
  while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == 0 && ++n < (1 << 20)) {}
  res[0] = __hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) != 0; res[1] = n;
}
// straight-line loads: does bit 31 put a vmcnt(0) after each load? (ISA read only)
#define LINE(name, AUX) extern "C" __global__ void line_##name(int* p, int* out) {                     \
  __amdgpu_buffer_rsrc_t r = rsrc_of(p); int s = 0;                                                     \
  _Pragma("unroll") for (int i = 0; i < 8; ++i) s += __builtin_amdgcn_raw_buffer_load_b32(r, (threadIdx.x + i * 64) * 4, 0, AUX); \
  out[threadIdx.x] = s; }
LINE(aux17, 17)
LINE(bit31, (int)0x80000011)

// ---- split-K polls under residency (line 142) --------------------------------------------------------------------
// fp32 split-K: T tiles x S splits, workgroup b = s*T + t (split-major, so split S-1 is dispatched last). Each split
// sums its K chunk per lane, stores the partial (sc0 sc1), then raises its flag to `epoch`. ALL: every split polls
// the flags of all others (capped, s_sleep 2 a poll), then writes its share (lanes s*256/S..) of the tile's sum,
// NaN where a flag never came. LAST: only split S-1 polls (same cap) and writes the whole tile.
template <bool ALL>
__device__ void splitk(const float* x, float* part, int* flags, float* out, int T, int S, int KC, int epoch, int cap) {
  __shared__ int ok;
  const int b = blockIdx.x, s = b / T, t = b % T, l = threadIdx.x;
  const float* xs = x + (size_t)b * KC * 256;
  float acc = 0.f;
  for (int k = 0; k < KC; ++k) acc += xs[k * 256 + l] * (1.0f + 0.001f * k);
  asm volatile("global_store_dword %0, %1, off sc0 sc1" :: "v"(part + ((size_t)t * S + s) * 256 + l), "v"(acc) : "memory");
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
  __syncthreads();
  if (l == 0) __hip_atomic_store(flags + t * S + s, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
  if (!ALL && s != S - 1) return;
  if (l == 0) {
    int good = 1;
    for (int j = 0; j < S && good; ++j) {
      int n = 0;
      while (__hip_atomic_load(flags + t * S + j, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != epoch) {
        __builtin_amdgcn_s_sleep(2);
        if (++n >= cap) { good = 0; break; }
      }
    }
    ok = good;
  }
  __syncthreads();
  const int lo = ALL ? s * (256 / S) : 0, hi = ALL ? lo + 256 / S : 256;
  if (l < lo || l >= hi) return;
  float sum = 0.f;
  for (int j = 0; j < S; ++j) {
    float v;
    asm volatile("global_load_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(part + ((size_t)t * S + j) * 256 + l) : "memory");
    sum += v;
  }
  out[(size_t)t * 256 + l] = ok ? sum : __builtin_nanf("");
}
extern "C" __global__ __launch_bounds__(256) void splitk_all(const float* x, float* part, int* flags, float* out, int T, int S, int KC, int epoch, int cap) { splitk<true>(x, part, flags, out, T, S, KC, epoch, cap); }
extern "C" __global__ __launch_bounds__(256) void splitk_last(const float* x, float* part, int* flags, float* out, int T, int S, int KC, int epoch, int cap) { splitk<false>(x, part, flags, out, T, S, KC, epoch, cap); }

// ---- drains and the scheduler (line 132, E26) --------------------------------------------------------------------
// A chain of MFMAs, then a next-tile LDS-DMA prefetch into the LDS the epilogue reuses, then two side-effecting
// inline-asm drains `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier`, then the epilogue stages the MFMA results in that
// LDS, reads them back transposed and stores them. If the prefetch landed after the drains it would overwrite staged
// words with the prefetched pattern (a value no MFMA result here can take): out counts such words.
template <bool CLOBBER>
__device__ void drain(const float* a, const float* next, float* out, unsigned* hits) {
  __shared__ float buf[1024];
  const int tid = threadIdx.x, w = tid / 64, l = tid % 64;
  float av = a[tid], bv = a[256 + tid];
  typedef float f4 __attribute__((ext_vector_type(4)));
  f4 c = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 16; ++i) c = __builtin_amdgcn_mfma_f32_16x16x4f32(av + i, bv, c, 0, 0, 0);
#pragma unroll
  for (int j = 0; j < 4; ++j)
    __builtin_amdgcn_global_load_lds((__attribute__((address_space(1))) void*)(next + w * 256 + j * 64 + l), (__attribute__((address_space(3))) void*)&buf[w * 256 + j * 64], 4, 0, 0);
  if (CLOBBER) {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
  } else {
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier");
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier");
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) buf[tid * 4 + i] = c[i];
  __syncthreads();
  unsigned h = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) { float v = buf[(i * 256 + tid) ^ 1]; out[blockIdx.x * 1024 + i * 256 + tid] = v; h += v == -12345.0f; }
  if (h) atomicAdd(hits, h);
}
extern "C" __global__ __launch_bounds__(256) void drain_clobber(const float* a, const float* n, float* o, unsigned* h) { drain<true>(a, n, o, h); }
extern "C" __global__ __launch_bounds__(256) void drain_noclobber(const float* a, const float* n, float* o, unsigned* h) { drain<false>(a, n, o, h); }

// LDS bank-conflict microkernel: every wave issues ds_{read,write}_b{32,64} with lane l at a dword index given by
// `pat`, 8 instructions per s_waitcnt, `iters` times. Throughput bound: time ~ cycles per instruction.
#include <hip/hip_runtime.h>
__device__ __forceinline__ unsigned dword_of(int pat, unsigned l) {
  switch (pat) {
    case 0: return l;                    // l
    case 1: return 2 * l;                // 2l
    case 2: return 4 * l;                // 4l
    case 3: return 32 * l;               // 32l
    case 4: return 64 * l;               // 64l
    case 5: return 32 * l + (l >> 1);    // 32l + (l>>1)
    case 6: return 32 * l + (l & 31);    // 32l + (l&31)
    case 7: return 16 * l;               // 16l
    case 8: return 0;                    // broadcast
    default: return l;
  }
}
extern "C" __global__ void __launch_bounds__(256) lds_bank(int op, int pat, int iters, unsigned* out) {
  __shared__ unsigned lds[8192 + 64];   // 32 KiB + pad
  unsigned l = threadIdx.x & 63;
  for (int i = threadIdx.x; i < 8192 + 64; i += blockDim.x) lds[i] = i;
  __syncthreads();
  unsigned addr = dword_of(pat, l) * 4u;
  unsigned a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;
  unsigned v = l;
  if (op == 0) {
    for (int i = 0; i < iters; ++i) {
      asm volatile(
        "ds_read_b32 %0, %8\n ds_read_b32 %1, %8\n ds_read_b32 %2, %8\n ds_read_b32 %3, %8\n"
        "ds_read_b32 %4, %8\n ds_read_b32 %5, %8\n ds_read_b32 %6, %8\n ds_read_b32 %7, %8\n s_waitcnt lgkmcnt(0)"
        : "=v"(a0), "=v"(a1), "=v"(a2), "=v"(a3), "=v"(a4), "=v"(a5), "=v"(a6), "=v"(a7) : "v"(addr) : "memory");
      v ^= a0 ^ a1 ^ a2 ^ a3 ^ a4 ^ a5 ^ a6 ^ a7;
    }
  } else if (op == 1) {
    for (int i = 0; i < iters; ++i) {
      asm volatile(
        "ds_write_b32 %0, %1\n ds_write_b32 %0, %1\n ds_write_b32 %0, %1\n ds_write_b32 %0, %1\n"
        "ds_write_b32 %0, %1\n ds_write_b32 %0, %1\n ds_write_b32 %0, %1\n ds_write_b32 %0, %1\n s_waitcnt lgkmcnt(0)"
        :: "v"(addr), "v"(v) : "memory");
    }
  } else if (op == 2) {
    typedef unsigned u2 __attribute__((ext_vector_type(2)));
    u2 b0, b1, b2, b3, b4, b5, b6, b7;
    for (int i = 0; i < iters; ++i) {
      asm volatile(
        "ds_read_b64 %0, %8\n ds_read_b64 %1, %8\n ds_read_b64 %2, %8\n ds_read_b64 %3, %8\n"
        "ds_read_b64 %4, %8\n ds_read_b64 %5, %8\n ds_read_b64 %6, %8\n ds_read_b64 %7, %8\n s_waitcnt lgkmcnt(0)"
        : "=v"(b0), "=v"(b1), "=v"(b2), "=v"(b3), "=v"(b4), "=v"(b5), "=v"(b6), "=v"(b7) : "v"(addr) : "memory");
      u2 s = b0 ^ b1 ^ b2 ^ b3 ^ b4 ^ b5 ^ b6 ^ b7;
      v ^= s.x ^ s.y;
    }
  } else {
    typedef unsigned u2 __attribute__((ext_vector_type(2)));
    u2 w = {v, v + 1};
    for (int i = 0; i < iters; ++i) {
      asm volatile(
        "ds_write_b64 %0, %1\n ds_write_b64 %0, %1\n ds_write_b64 %0, %1\n ds_write_b64 %0, %1\n"
        "ds_write_b64 %0, %1\n ds_write_b64 %0, %1\n ds_write_b64 %0, %1\n ds_write_b64 %0, %1\n s_waitcnt lgkmcnt(0)"
        :: "v"(addr), "v"(w) : "memory");
    }
  }
  if (v == 0xdeadbeefu) out[blockIdx.x * blockDim.x + threadIdx.x] = v + lds[l];
}

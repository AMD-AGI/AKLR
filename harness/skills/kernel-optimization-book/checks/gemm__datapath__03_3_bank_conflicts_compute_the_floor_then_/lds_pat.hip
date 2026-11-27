// LDS access-pattern probe: lane l of each wave issues one LDS instruction at byte offset offs[l] (read from global
// memory once), 8 instructions then s_waitcnt lgkmcnt(0), ITERS times (throughput mode). LAT kernels wait after
// every read (dependent latency mode). DUMP kernels issue the read once and store what each lane got.
#include <hip/hip_runtime.h>
typedef unsigned u1;
typedef unsigned u2 __attribute__((ext_vector_type(2)));
typedef unsigned u4 __attribute__((ext_vector_type(4)));
#define LDS_DW 16384  // 64 KiB

__device__ inline unsigned fold(u1 v) { return v; }
__device__ inline unsigned fold(u2 v) { return v.x ^ v.y; }
__device__ inline unsigned fold(u4 v) { return v.x ^ v.y ^ v.z ^ v.w; }

#define R1(INS, r) asm volatile(INS : "=v"(r) : "v"(addr))
#define READ8(INS, T)                                                                                  \
  T r0, r1, r2, r3, r4, r5, r6, r7;                                                                    \
  R1(INS, r0); R1(INS, r1); R1(INS, r2); R1(INS, r3); R1(INS, r4); R1(INS, r5); R1(INS, r6); R1(INS, r7); \
  asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r0), "+v"(r1), "+v"(r2), "+v"(r3), "+v"(r4), "+v"(r5),   \
               "+v"(r6), "+v"(r7));                                                                    \
  acc ^= fold(r0) ^ fold(r1) ^ fold(r2) ^ fold(r3) ^ fold(r4) ^ fold(r5) ^ fold(r6) ^ fold(r7);
#define LAT8(INS, T)                                                                                   \
  for (int j = 0; j < 8; ++j) {                                                                        \
    T r; R1(INS, r); asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r)); acc ^= fold(r);                   \
  }
#define WRITE8(INS, T)                                                                                 \
  for (int j = 0; j < 8; ++j) asm volatile(INS ::"v"(addr), "v"(val));                                 \
  asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(val));                                                    \
  val += (T)1;

#define PROLOGUE                                                                                       \
  __shared__ unsigned lds[LDS_DW];                                                                     \
  for (int i = threadIdx.x; i < LDS_DW; i += blockDim.x) lds[i] = i;                                   \
  __syncthreads();                                                                                     \
  unsigned lane = threadIdx.x & 63;                                                                    \
  unsigned addr = (unsigned)(uintptr_t)(&lds[0]) + offs[lane];

#define KERNEL(NAME, BODY, INS, T)                                                                     \
  extern "C" __global__ void NAME(unsigned* out, const unsigned* offs, int iters) {                     \
    PROLOGUE                                                                                           \
    unsigned acc = 0;                                                                                  \
    T val = (T)threadIdx.x;                                                                            \
    (void)val;                                                                                         \
    for (int it = 0; it < iters; ++it) { BODY(INS, T) }                                                \
    __syncthreads();                                                                                   \
    acc ^= lds[threadIdx.x];                                                                           \
    out[blockIdx.x * blockDim.x + threadIdx.x] = acc;                                                  \
  }
#define DUMP(NAME, INS, T, W)                                                                          \
  extern "C" __global__ void NAME(unsigned* out, const unsigned* offs, int iters) {                     \
    PROLOGUE                                                                                           \
    T r; R1(INS, r); asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r));                                   \
    for (int j = 0; j < W; ++j) out[threadIdx.x * 4 + j] = ((unsigned*)&r)[j];                         \
  }

KERNEL(rd_b32, READ8, "ds_read_b32 %0, %1", u1)
KERNEL(rd_b64, READ8, "ds_read_b64 %0, %1", u2)
KERNEL(rd_b128, READ8, "ds_read_b128 %0, %1", u4)
KERNEL(rd2_b64, READ8, "ds_read2_b64 %0, %1 offset1:1", u4)
KERNEL(lat_b32, LAT8, "ds_read_b32 %0, %1", u1)
KERNEL(wr_b32, WRITE8, "ds_write_b32 %0, %1", u1)
KERNEL(wr_b128, WRITE8, "ds_write_b128 %0, %1", u4)
#define READ8X2(INS, T)                                                                                \
  u2 a0, a1, a2, a3, b0, b1, b2, b3;                                                                   \
  R1("ds_read2_b32 %0, %1 offset1:1", a0); R1("ds_read2_b32 %0, %1 offset0:2 offset1:3", b0);          \
  R1("ds_read2_b32 %0, %1 offset1:1", a1); R1("ds_read2_b32 %0, %1 offset0:2 offset1:3", b1);          \
  R1("ds_read2_b32 %0, %1 offset1:1", a2); R1("ds_read2_b32 %0, %1 offset0:2 offset1:3", b2);          \
  R1("ds_read2_b32 %0, %1 offset1:1", a3); R1("ds_read2_b32 %0, %1 offset0:2 offset1:3", b3);          \
  asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(a0), "+v"(a1), "+v"(a2), "+v"(a3), "+v"(b0), "+v"(b1),   \
               "+v"(b2), "+v"(b3));                                                                    \
  acc ^= fold(a0) ^ fold(a1) ^ fold(a2) ^ fold(a3) ^ fold(b0) ^ fold(b1) ^ fold(b2) ^ fold(b3);
// 2 x ds_read2_b32 per 16 bytes, 4 x 16 bytes per group: the same bytes per group as 4 ds_read_b128 (half of READ8)
KERNEL(rd2x2_b32, READ8X2, "", u1)
DUMP(dump_b32, "ds_read_b32 %0, %1", u1, 1)
DUMP(dump_b64, "ds_read_b64 %0, %1", u2, 2)
DUMP(dump_b128, "ds_read_b128 %0, %1", u4, 4)
DUMP(dump2_b64, "ds_read2_b64 %0, %1 offset1:1", u4, 4)

// What LLVM emits for a 16-byte LDS load at a runtime offset when it knows 4-, 8- or 16-byte alignment.
template <int A>
__device__ void ld16(unsigned* out, const unsigned* offs, int iters) {
  PROLOGUE
  (void)addr;
  unsigned acc = 0;
  const char* base = (const char*)lds + offs[lane];
  for (int it = 0; it < iters; ++it) {
    const u4* p = (const u4*)__builtin_assume_aligned(base + (it & 0) * 16, A);
    u4 v;
    __builtin_memcpy(&v, p, 16);
    acc ^= fold(v);
    asm volatile("" : "+v"(acc));
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc;
}
extern "C" __global__ void cc_align4(unsigned* o, const unsigned* f, int n) { ld16<4>(o, f, n); }
extern "C" __global__ void cc_align8(unsigned* o, const unsigned* f, int n) { ld16<8>(o, f, n); }
extern "C" __global__ void cc_align16(unsigned* o, const unsigned* f, int n) { ld16<16>(o, f, n); }

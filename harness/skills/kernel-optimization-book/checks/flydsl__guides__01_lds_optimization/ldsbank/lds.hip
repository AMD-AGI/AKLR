// LDS bank-conflict microbenchmark. Each lane reads LDS at a byte offset taken from a 64-entry table (the same
// pattern in every wave), with one ds_read instruction chosen at compile time (inline asm, offset0 0). Per loop
// iteration a wave issues U reads, waits (s_waitcnt lgkmcnt(0)) and folds the results into the next address
// (the LDS holds zeros, `zero` is a kernel argument equal to 0: a dependent chain the compiler cannot fold).
// U=1 on one 64-thread block: the latency of one read. U=8 on 1024 256-thread blocks: LDS throughput.
// COL=1: the address of read j of iteration it adds column chunk c = (it*U+j) & 15 (16 bytes each), XORed with
// the lane's table entry xm when SWZ=1 (an XOR swizzle recomputed for every read) or not when SWZ=0.
#include <hip/hip_runtime.h>
typedef int i2 __attribute__((ext_vector_type(2)));
typedef int i4 __attribute__((ext_vector_type(4)));
#define LDS_BYTES 32768

template <int OP> struct RT { typedef int T; };
template <> struct RT<2> { typedef i2 T; };
template <> struct RT<3> { typedef i4 T; };
template <> struct RT<4> { typedef i2 T; };
template <> struct RT<5> { typedef i4 T; };
__device__ __forceinline__ int fold(int r) { return r; }
__device__ __forceinline__ int fold(i2 r) { return r[0] ^ r[1]; }
__device__ __forceinline__ int fold(i4 r) { return r[0] ^ r[3]; }

// the read's result register is "=&v" and is only consumed after wait_all below, which names it as "+v": the
// compiler can neither use it before the s_waitcnt nor give two reads in flight the same register
template <int OP, int IMM, typename T>
__device__ __forceinline__ void rd(T& r, unsigned a) {
  if constexpr (OP == 0) asm volatile("ds_read_b32 %0, %1" : "=&v"(r) : "v"(a));
  else if constexpr (OP == 1) asm volatile("ds_read_u16 %0, %1" : "=&v"(r) : "v"(a));
  else if constexpr (OP == 2) asm volatile("ds_read_b64 %0, %1" : "=&v"(r) : "v"(a));
  else if constexpr (OP == 3) asm volatile("ds_read_b128 %0, %1" : "=&v"(r) : "v"(a));
  else if constexpr (OP == 4) asm volatile("ds_read2_b32 %0, %1 offset1:%2" : "=&v"(r) : "v"(a), "i"(IMM));
  else asm volatile("ds_read2_b64 %0, %1 offset1:%2" : "=&v"(r) : "v"(a), "i"(IMM));
}
template <typename T> __device__ __forceinline__ void wait_all(T* r, int u) {
  if (u == 1) asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r[0]) :: "memory");
  else asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(r[0]), "+v"(r[1]), "+v"(r[2]), "+v"(r[3]), "+v"(r[4]), "+v"(r[5]),
                    "+v"(r[6]), "+v"(r[7]) :: "memory");
}

template <int OP, int IMM, int U, int COL, int SWZ>
__global__ __launch_bounds__(256) void bench(const int* offs, const int* xms, int* out, int iters, int zero) {
  __shared__ int lds[LDS_BYTES / 4];
  int t = threadIdx.x;
  for (int i = t; i < LDS_BYTES / 4; i += blockDim.x) lds[i] = 0;
  __syncthreads();
  unsigned base = (unsigned)offs[t & 63];
  unsigned xm = (unsigned)xms[t & 63];
  int acc = 0;
  for (int it = 0; it < iters; ++it) {
    typename RT<OP>::T r[U];
#pragma unroll
    for (int j = 0; j < U; ++j) {
      unsigned a = base;
      if constexpr (COL) {
        unsigned c = (unsigned)(it * U + j) & 15u;
        if constexpr (SWZ) c ^= xm;
        a += c << 4;
      }
      rd<OP, IMM>(r[j], a);
    }
    wait_all(r, U);
    int x = 0;
#pragma unroll
    for (int j = 0; j < U; ++j) x ^= fold(r[j]);
    acc ^= x;
    base += (unsigned)(x & zero);
  }
  out[blockIdx.x * blockDim.x + t] = acc;
}

typedef void (*K)(const int*, const int*, int*, int, int);
struct V { const char* name; K lat; K thr; };
#define VAR(name, OP, IMM, COL, SWZ) {name, bench<OP, IMM, 1, COL, SWZ>, bench<OP, IMM, 8, COL, SWZ>}
static V vars[] = {
  VAR("ds_read_b32", 0, 0, 0, 0), VAR("ds_read_u16", 1, 0, 0, 0), VAR("ds_read_b64", 2, 0, 0, 0),
  VAR("ds_read_b128", 3, 0, 0, 0),
  VAR("ds_read2_b32_o1", 4, 1, 0, 0), VAR("ds_read2_b32_o32", 4, 32, 0, 0), VAR("ds_read2_b32_o64", 4, 64, 0, 0),
  VAR("ds_read2_b32_o128", 4, 128, 0, 0), VAR("ds_read2_b32_o192", 4, 192, 0, 0),
  VAR("ds_read2_b64_o1", 5, 1, 0, 0), VAR("ds_read2_b64_o16", 5, 16, 0, 0), VAR("ds_read2_b64_o32", 5, 32, 0, 0),
  VAR("ds_read2_b64_o64", 5, 64, 0, 0), VAR("ds_read2_b64_o128", 5, 128, 0, 0),
  VAR("ds_read_b128_col", 3, 0, 1, 0), VAR("ds_read_b128_col_xor", 3, 0, 1, 1),
};
static const int NV = sizeof(vars) / sizeof(vars[0]);
extern "C" int n_variants() { return NV; }
extern "C" const char* variant_name(int v) { return vars[v].name; }
// mode 0: latency (one 64-thread block, U=1); mode 1: throughput (1024 blocks of 256 threads, U=8)
extern "C" int launch(int v, int mode, const int* offs, const int* xms, int* out, int iters, void* stream) {
  if (mode == 0) hipLaunchKernelGGL(vars[v].lat, dim3(1), dim3(64), 0, (hipStream_t)stream, offs, xms, out, iters, 0);
  else hipLaunchKernelGGL(vars[v].thr, dim3(1024), dim3(256), 0, (hipStream_t)stream, offs, xms, out, iters, 0);
  return (int)hipGetLastError();
}

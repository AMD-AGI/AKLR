// LDS / MFMA microbenchmark: per loop iteration a wave issues R ds_read_b128 (no bank conflicts, lane*16 B),
// waits for them (s_waitcnt lgkmcnt(0): a dependent LDS wait), then M v_mfma_f32_16x16x32_bf16 on one
// accumulator chain; S>0 adds s_sleep S per iteration (same instruction mix, idle port).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
typedef float f4 __attribute__((ext_vector_type(4)));
typedef int i4 __attribute__((ext_vector_type(4)));

template <int R, int M, int S>
__global__ __launch_bounds__(256) void bench(float* out, int iters) {
  __shared__ i4 lds[1024];  // 16 KiB
  int t = threadIdx.x;
  for (int i = t; i < 1024; i += 256) lds[i] = i4{i, i + 1, i + 2, i + 3};
  __syncthreads();
  unsigned addr = (unsigned)((t & 63) * 16 + (t >> 6) * 1024);
  f4 acc = {0, 0, 0, 0};
  i4 x = {1, 2, 3, 4}, y = {5, 6, 7, 8};
  for (int it = 0; it < iters; ++it) {
    i4 r[R > 0 ? R : 1];
#pragma unroll
    for (int j = 0; j < R; ++j)
      asm volatile("ds_read_b128 %0, %1 offset:%2" : "=v"(r[j]) : "v"(addr), "i"((j * 4096) % 12288));
    if (R > 0) {
      asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#pragma unroll
      for (int j = 0; j < R; ++j) x ^= r[j];
    }
#pragma unroll
    for (int j = 0; j < M; ++j)
      asm volatile("v_mfma_f32_16x16x32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(x), "v"(y));
    if (S > 0) asm volatile("s_sleep %0" ::"i"(S));
  }
  out[blockIdx.x * 256 + t] = acc[0] + acc[1] + acc[2] + acc[3] + (float)(x[0] + x[1] + x[2] + x[3]);
}

struct V { const char* name; void (*k)(float*, int); };
#define VAR(R, M, S) {"r" #R "_m" #M "_s" #S, bench<R, M, S>}
static V vars[] = {VAR(8, 2, 0), VAR(4, 2, 0), VAR(8, 2, 32), VAR(2, 16, 0), VAR(1, 16, 0),
                   VAR(4, 16, 0), VAR(2, 8, 0), VAR(1, 8, 0), VAR(0, 2, 0), VAR(8, 0, 0)};
static const int NV = sizeof(vars) / sizeof(vars[0]);

extern "C" int n_variants() { return NV; }
extern "C" const char* variant_name(int v) { return vars[v].name; }
// blocks_per_cu: 256-thread blocks per CU, 1 -> one wave per SIMD, 8 -> eight
extern "C" int launch(int v, float* out, int blocks_per_cu, int iters, void* stream) {
  hipLaunchKernelGGL(vars[v].k, dim3(256 * blocks_per_cu), dim3(256), 0, (hipStream_t)stream, out, iters);
  return (int)hipGetLastError();
}

#ifdef BENCH_MAIN
int main(int argc, char** argv) {  // lds_exe <variant name> <blocks_per_cu> <iters>
  int v = 0;
  for (; v < NV; ++v) if (!strcmp(vars[v].name, argv[1])) break;
  int bpc = atoi(argv[2]), iters = atoi(argv[3]);
  float* out; hipMalloc(&out, 256 * 16 * 256 * sizeof(float));
  for (int i = 0; i < 4; ++i) launch(v, out, bpc, iters, 0);
  hipDeviceSynchronize();
  return 0;
}
#endif

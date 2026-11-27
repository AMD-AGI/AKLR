// Microbenchmarks for check_1 (MfmaUtil, occupancy and latency counters) and check_3 (ATT stall attribution).
// ./mfma <kernel> <waves_per_simd> <launches>; every kernel runs on 256 blocks (one per CU), 4*w waves a block.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

typedef __attribute__((ext_vector_type(8))) __bf16 bf16x8;
typedef __attribute__((ext_vector_type(4))) float f32x4;
typedef __attribute__((ext_vector_type(16))) float f32x16;
typedef __attribute__((ext_vector_type(8))) int i32x8;

#define TOTAL_PER_SIMD 16384  // MFMAs per SIMD, whatever the wave count

// independent MFMAs: 4 accumulators, no memory reads in the loop
__global__ void mfma16_indep(float* out, int iters) {
  bf16x8 a = (bf16x8)(__bf16)(threadIdx.x * 1e-3f), b = (bf16x8)(__bf16)1.0f;
  f32x4 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
  for (int i = 0; i < iters; i += 4) {
    c0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c0, 0, 0, 0);
    c1 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c1, 0, 0, 0);
    c2 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c2, 0, 0, 0);
    c3 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c3, 0, 0, 0);
  }
  f32x4 s = c0 + c1 + c2 + c3;
  out[blockIdx.x * blockDim.x + threadIdx.x] = s[0] + s[1] + s[2] + s[3];
}

// one accumulator: every MFMA waits for the one before it
__global__ void mfma16_chain(float* out, int iters) {
  bf16x8 a = (bf16x8)(__bf16)(threadIdx.x * 1e-3f), b = (bf16x8)(__bf16)1.0f;
  f32x4 c0 = {0};
  for (int i = 0; i < iters; ++i) c0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c0, 0, 0, 0);
  out[blockIdx.x * blockDim.x + threadIdx.x] = c0[0] + c0[1] + c0[2] + c0[3];
}

__global__ void mfma32_indep(float* out, int iters) {
  bf16x8 a = (bf16x8)(__bf16)(threadIdx.x * 1e-3f), b = (bf16x8)(__bf16)1.0f;
  f32x16 c0 = {0}, c1 = {0};
  for (int i = 0; i < iters; i += 2) {
    c0 = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c0, 0, 0, 0);
    c1 = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c1, 0, 0, 0);
  }
  f32x16 s = c0 + c1;
  out[blockIdx.x * blockDim.x + threadIdx.x] = s[0] + s[5] + s[15];
}

// fp8 (e4m3) 16x16x128, plain and with MX block scales: the two instruction kinds of E34's kernels
__global__ void fp8_plain(float* out, int iters) {
  i32x8 a = (i32x8)(int)(0x38383838 + threadIdx.x), b = (i32x8)0x38383838;
  f32x4 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
  for (int i = 0; i < iters; i += 4) {
    c0 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c0, 0, 0, 0, 0, 0, 0);
    c1 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c1, 0, 0, 0, 0, 0, 0);
    c2 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c2, 0, 0, 0, 0, 0, 0);
    c3 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c3, 0, 0, 0, 0, 0, 0);
  }
  f32x4 s = c0 + c1 + c2 + c3;
  out[blockIdx.x * blockDim.x + threadIdx.x] = s[0] + s[1] + s[2] + s[3];
}

__global__ void fp8_scaled(float* out, int iters) {
  i32x8 a = (i32x8)(int)(0x38383838 + threadIdx.x), b = (i32x8)0x38383838;
  int sa = 127 + (threadIdx.x & 1), sb = 127;
  f32x4 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
  for (int i = 0; i < iters; i += 4) {
    c0 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c0, 0, 0, 0, sa, 0, sb);
    c1 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c1, 0, 0, 0, sa, 0, sb);
    c2 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c2, 0, 0, 0, sa, 0, sb);
    c3 = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c3, 0, 0, 0, sa, 0, sb);
  }
  f32x4 s = c0 + c1 + c2 + c3;
  out[blockIdx.x * blockDim.x + threadIdx.x] = s[0] + s[1] + s[2] + s[3];
}

// fp8 16x16x32 (the CDNA3 fp8 MFMA, still on gfx950)
__global__ void fp8_k32(float* out, int iters) {
  long a = 0x3838383838383838l + threadIdx.x, b = 0x3838383838383838l;
  f32x4 c0 = {0}, c1 = {0}, c2 = {0}, c3 = {0};
  for (int i = 0; i < iters; i += 4) {
    c0 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c0, 0, 0, 0);
    c1 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c1, 0, 0, 0);
    c2 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c2, 0, 0, 0);
    c3 = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(a, b, c3, 0, 0, 0);
  }
  f32x4 s = c0 + c1 + c2 + c3;
  out[blockIdx.x * blockDim.x + threadIdx.x] = s[0] + s[1] + s[2] + s[3];
}

// global load issued just before the MFMA that consumes it (ATT: where is the wait charged)
__global__ void att_gload(float* out, const bf16x8* src, int iters) {
  bf16x8 b = (bf16x8)(__bf16)1.0f;
  f32x4 c0 = {0};
  const bf16x8* p = src + (blockIdx.x * blockDim.x + threadIdx.x);
  for (int i = 0; i < iters; ++i) {
    bf16x8 a = __builtin_nontemporal_load(p + (size_t)i * 256 * 1024);
    c0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c0, 0, 0, 0);
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = c0[0] + c0[1] + c0[2] + c0[3];
}

// LDS read (ds_read_b128) just before the MFMA that consumes it
__global__ void att_lds(float* out, int iters) {
  __shared__ bf16x8 lds[1024];
  lds[threadIdx.x] = (bf16x8)(__bf16)(threadIdx.x * 1e-3f);
  __syncthreads();
  bf16x8 b = (bf16x8)(__bf16)1.0f;
  f32x4 c0 = {0};
  int idx = threadIdx.x;
  for (int i = 0; i < iters; ++i) {
    bf16x8 a = lds[idx];
    c0 = __builtin_amdgcn_mfma_f32_16x16x32_bf16(a, b, c0, 0, 0, 0);
    idx = (idx + (int)c0[0] + 1) & 1023;  // the next address depends on the MFMA: no load runs ahead
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = c0[0] + c0[1] + c0[2] + c0[3];
}

// streaming read for VmemLatency: every lane reads 16 B a step, the whole grid sweeps a 1 GiB buffer
typedef __attribute__((ext_vector_type(4))) float fv4;
__global__ void stream_read(float* out, const fv4* src, size_t n) {
  fv4 acc = {0, 0, 0, 0};
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    fv4 v = __builtin_nontemporal_load(src + i);
    acc += v;
  }
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc[0] + acc[1] + acc[2] + acc[3];
}

// a dependent chain of global loads (pointer chase in a 1 GiB buffer): cycles per load from s_memtime
__global__ void chase_global(float* out, const unsigned* next, int iters, long long* cycles) {
  unsigned j = (blockIdx.x * 7919u + threadIdx.x * 64u) & ((1u << 28) - 1);
  long long t0 = clock64();
  for (int i = 0; i < iters; ++i) j = __builtin_nontemporal_load(next + j);
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = (float)j;
  if (threadIdx.x == 0) cycles[blockIdx.x] = t1 - t0;
}

// a dependent chain of LDS reads: cycles per read from s_memtime, and LdsLatency on the same kernel
__global__ void chase_lds(float* out, int iters, long long* cycles) {
  __shared__ unsigned lds[4096];
  for (int i = threadIdx.x; i < 4096; i += blockDim.x) lds[i] = (i * 1031u + 17u) & 4095u;
  __syncthreads();
  unsigned j = threadIdx.x;
  long long t0 = clock64();
  for (int i = 0; i < iters; ++i) j = lds[j];
  long long t1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = (float)j;
  if (threadIdx.x == 0) cycles[blockIdx.x] = t1 - t0;
}

int main(int argc, char** argv) {
  const char* k = argv[1];
  int w = argc > 2 ? atoi(argv[2]) : 1;
  int launches = argc > 3 ? atoi(argv[3]) : 5;
  int threads = 256 * w, blocks = 256;
  float* out; hipMalloc(&out, sizeof(float) * blocks * 4096);  // stream_read writes one float a thread of 1024 blocks of 1024
  long long* cyc; hipMalloc(&cyc, sizeof(long long) * blocks);
  void* big = nullptr;
  size_t big_bytes = (size_t)1 << 30;
  if (!strncmp(k, "att_gload", 9) || !strcmp(k, "stream_read") || !strcmp(k, "chase_global")) {
    hipMalloc(&big, big_bytes + (1 << 24));
    hipMemset(big, 0, big_bytes);
    if (!strcmp(k, "chase_global")) {  // a random permutation-like walk: next[i] = (i*a + c) mod 2^28
      unsigned* h = (unsigned*)malloc(big_bytes);
      for (size_t i = 0; i < ((size_t)1 << 28); ++i) h[i] = (unsigned)((i * 2654435761ull + 40503ull) & ((1u << 28) - 1));
      hipMemcpy(big, h, big_bytes, hipMemcpyHostToDevice);
      free(h);
    }
  }
  int iters = TOTAL_PER_SIMD / w;
  for (int l = 0; l < launches; ++l) {
    if (!strcmp(k, "mfma16_indep")) mfma16_indep<<<blocks, threads>>>(out, iters);
    else if (!strcmp(k, "mfma16_chain")) mfma16_chain<<<blocks, threads>>>(out, iters);
    else if (!strcmp(k, "mfma32_indep")) mfma32_indep<<<blocks, threads>>>(out, iters);
    else if (!strcmp(k, "fp8_plain")) fp8_plain<<<blocks, threads>>>(out, iters);
    else if (!strcmp(k, "fp8_k32")) fp8_k32<<<blocks, threads>>>(out, iters);
    else if (!strcmp(k, "fp8_scaled")) fp8_scaled<<<blocks, threads>>>(out, iters);
    else if (!strcmp(k, "att_gload")) att_gload<<<blocks, threads>>>(out, (const bf16x8*)big, 64 / w);
    else if (!strcmp(k, "att_lds")) att_lds<<<blocks, threads>>>(out, 512 / w);
    else if (!strcmp(k, "stream_read")) stream_read<<<blocks * 4, 1024>>>(out, (const fv4*)big, big_bytes / 16);
    else if (!strcmp(k, "chase_global")) chase_global<<<blocks, 64 * w>>>(out, (const unsigned*)big, 256, cyc);
    else if (!strcmp(k, "chase_lds")) chase_lds<<<blocks, 64 * w>>>(out, 4096, cyc);
    else { fprintf(stderr, "unknown kernel %s\n", k); return 2; }
  }
  hipDeviceSynchronize();
  if (!strncmp(k, "chase", 5)) {
    long long h[256]; hipMemcpy(h, cyc, sizeof(h), hipMemcpyDeviceToHost);
    double s = 0; for (int i = 0; i < blocks; ++i) s += h[i];
    int it = !strcmp(k, "chase_lds") ? 4096 : 256;
    printf("CYCLES_PER_STEP %.2f\n", s / blocks / it);
  }
  printf("OK %s\n", hipGetErrorString(hipGetLastError()));
  return 0;
}

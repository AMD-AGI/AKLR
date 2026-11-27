// Loads and stores through a hand-built buffer resource (V#) on gfx950: each case passes the four descriptor
// words as kernel arguments (uniform -> SGPRs) and reports what 64 lanes read, or whether a store landed.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>

typedef int32_t i32x4 __attribute__((ext_vector_type(4)));
__device__ int32_t raw_load(i32x4 rsrc, int32_t voff, int32_t soff, int32_t aux) __asm("llvm.amdgcn.raw.buffer.load.i32");
__device__ float raw_load_format(i32x4 rsrc, int32_t voff, int32_t soff, int32_t aux) __asm("llvm.amdgcn.raw.buffer.load.format.f32");
__device__ void raw_store(int32_t v, i32x4 rsrc, int32_t voff, int32_t soff, int32_t aux) __asm("llvm.amdgcn.raw.buffer.store.i32");

__global__ void k_load(int32_t w0, int32_t w1, int32_t w2, int32_t w3, int32_t *out, int fmt) {
  i32x4 r = {w0, w1, w2, w3};
  int t = threadIdx.x;
  if (fmt) out[t] = __float_as_int(raw_load_format(r, t * 4, 0, 0));
  else out[t] = raw_load(r, t * 4, 0, 0);
}
__global__ void k_store(int32_t w0, int32_t w1, int32_t w2, int32_t w3) {
  i32x4 r = {w0, w1, w2, w3};
  int t = threadIdx.x;
  raw_store(0x5A5A0000 + t, r, t * 4, 0, 0);
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("ERR %s\n", hipGetErrorString(e)); return 1; } } while (0)

int main(int argc, char **argv) {
  // argv: op(load|loadfmt|store) w0..w3 mode: "src" fills words 0/1 with the source buffer's address,
  // "zero" uses the words given (all zeros case)
  const char *op = argv[1];
  uint32_t w[4]; for (int i = 0; i < 4; i++) w[i] = (uint32_t)strtoul(argv[2 + i], nullptr, 0);
  int use_src = strcmp(argv[6], "src") == 0;
  int32_t *src, *out; int32_t host[64];
  CK(hipMalloc(&src, 256)); CK(hipMalloc(&out, 256));
  for (int i = 0; i < 64; i++) host[i] = 1000 + i;
  CK(hipMemcpy(src, host, 256, hipMemcpyHostToDevice));
  for (int i = 0; i < 64; i++) host[i] = -7;   // sentinel in the output
  CK(hipMemcpy(out, host, 256, hipMemcpyHostToDevice));
  if (use_src) {
    uint64_t a = (uint64_t)src; w[0] = (uint32_t)a; w[1] = (w[1] & 0xFFFF0000u) | (uint32_t)(a >> 32);
  }
  if (!strcmp(op, "store")) {
    hipLaunchKernelGGL(k_store, dim3(1), dim3(64), 0, 0, w[0], w[1], w[2], w[3]);
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(host, src, 256, hipMemcpyDeviceToHost));
    int landed = 0; for (int i = 0; i < 64; i++) landed += host[i] == 0x5A5A0000 + i;
    printf("RESULT landed=%d intact=%d\n", landed, 64 - landed);
  } else {
    hipLaunchKernelGGL(k_load, dim3(1), dim3(64), 0, 0, w[0], w[1], w[2], w[3], out, !strcmp(op, "loadfmt"));
    CK(hipDeviceSynchronize());
    CK(hipMemcpy(host, out, 256, hipMemcpyDeviceToHost));
    int data = 0, zero = 0, fdata = 0;
    for (int i = 0; i < 64; i++) {
      data += host[i] == 1000 + i; zero += host[i] == 0;
      float f; memcpy(&f, &host[i], 4); fdata += f == (float)(1000 + i);
    }
    printf("RESULT data=%d zero=%d other=%d first=0x%08x\n", data, zero, 64 - data - zero, (uint32_t)host[0]);
  }
  return 0;
}

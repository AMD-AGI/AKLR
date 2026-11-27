// Probe: do GLOBAL_LOAD_LDS_* and SCRATCH_LOAD_LDS_* write global/scratch data into LDS on this GPU?
// One wave of 64 lanes; M0 = LDS base; lane i's element must land at M0 + i*size.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

__global__ void k_global_x4(const uint32_t* src, uint32_t* out) {
  __shared__ uint32_t lds[64 * 4];
  int t = threadIdx.x;
  for (int i = t; i < 256; i += 64) lds[i] = 0xdeadbeef;
  __syncthreads();
  const uint32_t* p = src + t * 4;
  uint32_t base = (uint32_t)(uintptr_t)(__attribute__((address_space(3))) uint32_t*)lds;
  asm volatile("s_mov_b32 m0, %1\n s_nop 0\n global_load_lds_dwordx4 %0, off\n s_waitcnt vmcnt(0)"
               :: "v"(p), "s"(base) : "memory", "m0");
  __syncthreads();
  for (int i = t; i < 256; i += 64) out[i] = lds[i];
}

__global__ void k_global_dword(const uint32_t* src, uint32_t* out) {
  __shared__ uint32_t lds[64];
  int t = threadIdx.x;
  lds[t] = 0xdeadbeef;
  __syncthreads();
  const uint32_t* p = src + t;
  uint32_t base = (uint32_t)(uintptr_t)(__attribute__((address_space(3))) uint32_t*)lds;
  asm volatile("s_mov_b32 m0, %1\n s_nop 0\n global_load_lds_dword %0, off\n s_waitcnt vmcnt(0)"
               :: "v"(p), "s"(base) : "memory", "m0");
  __syncthreads();
  out[t] = lds[t];
}

__global__ void k_scratch_dword(const uint32_t* src, uint32_t* out) {
  __shared__ uint32_t lds[64];
  int t = threadIdx.x;
  volatile uint32_t priv[16];
  for (int i = 0; i < 16; ++i) priv[i] = src[t] + i;   // private array lives in scratch
  lds[t] = 0xdeadbeef;
  __syncthreads();
  uint32_t paddr = (uint32_t)(uintptr_t)(__attribute__((address_space(5))) volatile uint32_t*)&priv[t & 15];
  uint32_t base = (uint32_t)(uintptr_t)(__attribute__((address_space(3))) uint32_t*)lds;
  asm volatile("s_waitcnt vmcnt(0)\n s_mov_b32 m0, %1\n s_nop 0\n scratch_load_lds_dword %0, off\n s_waitcnt vmcnt(0)"
               :: "v"(paddr), "s"(base) : "memory", "m0");
  __syncthreads();
  out[t] = lds[t];
}

int main() {
  uint32_t h[256], o[256];
  for (int i = 0; i < 256; ++i) h[i] = 0x1000 + i * 7;
  uint32_t *d, *dout;
  hipMalloc(&d, sizeof h); hipMalloc(&dout, sizeof o);
  hipMemcpy(d, h, sizeof h, hipMemcpyHostToDevice);
  int bad;
  // global x4
  hipMemset(dout, 0, sizeof o);
  k_global_x4<<<1, 64>>>(d, dout); hipMemcpy(o, dout, sizeof o, hipMemcpyDeviceToHost);
  bad = 0; for (int i = 0; i < 256; ++i) bad += o[i] != h[i];
  printf("global_load_lds_dwordx4 mismatches %d of 256 (o[0]=%x o[255]=%x)\n", bad, o[0], o[255]);
  // global dword
  hipMemset(dout, 0, sizeof o);
  k_global_dword<<<1, 64>>>(d, dout); hipMemcpy(o, dout, sizeof o, hipMemcpyDeviceToHost);
  bad = 0; for (int i = 0; i < 64; ++i) bad += o[i] != h[i];
  printf("global_load_lds_dword mismatches %d of 64 (o[0]=%x o[63]=%x)\n", bad, o[0], o[63]);
  // scratch dword
  hipMemset(dout, 0, sizeof o);
  k_scratch_dword<<<1, 64>>>(d, dout); hipError_t e = hipMemcpy(o, dout, sizeof o, hipMemcpyDeviceToHost);
  bad = 0; for (int i = 0; i < 64; ++i) bad += o[i] != h[i] + (i & 15);
  printf("scratch_load_lds_dword mismatches %d of 64 (o[0]=%x o[63]=%x) err=%d\n", bad, o[0], o[63], (int)e);
  return 0;
}

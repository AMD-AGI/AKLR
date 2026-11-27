// LDS layout probe for gemm/correctness.md section 5: three separate __shared__ buffers declared A, B, C.
// Each kernel writes the LDS byte address of every buffer it uses (-1 for one it does not touch).
#include <hip/hip_runtime.h>
#include <stdint.h>
#ifndef SA
#define SA 1024
#endif
#ifndef SB
#define SB 8192
#endif
#ifndef SC
#define SC 2048
#endif
#ifndef USE_B
#define USE_B 1
#endif
#define LADDR(p) ((int)(uint32_t)(uintptr_t)(__attribute__((address_space(3))) void*)(p))

extern "C" __global__ void __launch_bounds__(64) layout(int* out) {
  __shared__ char A[SA];
  __shared__ char B[SB];
  __shared__ char C[SC];
  int t = threadIdx.x;
  ((volatile char*)A)[t] = (char)t;
#if USE_B
  ((volatile char*)B)[t] = (char)t;
#endif
  ((volatile char*)C)[t] = (char)t;
  __syncthreads();
  if (t == 0) {
    out[0] = LADDR(A);
#if USE_B
    out[1] = LADDR(B);
#else
    out[1] = -1;
#endif
    out[2] = LADDR(C);
    out[3] = ((volatile char*)A)[5] + ((volatile char*)C)[7];
  }
}

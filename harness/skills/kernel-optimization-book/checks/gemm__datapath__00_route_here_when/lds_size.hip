// A workgroup that allocates BYTES of static LDS, writes every dword and reads back the last one.
#include <hip/hip_runtime.h>
extern "C" __global__ void lds_fill(unsigned* out) {
  __shared__ unsigned lds[BYTES / 4];
  for (int i = threadIdx.x; i < BYTES / 4; i += blockDim.x) lds[i] = i + 1;
  __syncthreads();
  if (threadIdx.x == 0) out[0] = lds[BYTES / 4 - 1];
}

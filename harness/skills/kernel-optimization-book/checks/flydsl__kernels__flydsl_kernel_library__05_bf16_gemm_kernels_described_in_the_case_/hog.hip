// A workgroup that holds 160 KiB of LDS (the whole of a gfx950 CU's) and spins for `ticks` of the 100 MHz
// constant clock (s_memrealtime): G of them keep G CUs from taking any other workgroup for that long.
#include <hip/hip_runtime.h>
extern "C" __global__ void __launch_bounds__(64) hog(unsigned long long ticks, int* sink) {
    __shared__ int buf[160 * 1024 / 4];
    unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
    buf[threadIdx.x] = (int)t0;
    __syncthreads();
    while (__builtin_amdgcn_s_memrealtime() - t0 < ticks) { __builtin_amdgcn_s_sleep(100); }
    if (buf[(threadIdx.x + 1) % 64] == 12345 && sink) sink[blockIdx.x] = 1;
}

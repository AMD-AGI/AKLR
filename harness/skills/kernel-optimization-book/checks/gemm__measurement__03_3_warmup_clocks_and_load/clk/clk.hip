// Full-card VALU loop; every block records its shader-clock (clock64 = s_memtime) and constant-rate
// (wall_clock64 = s_memrealtime, 100 MHz) deltas: the in-kernel sclk of that block is dclock / dwall * 100 MHz.
#include <hip/hip_runtime.h>
extern "C" __global__ void __launch_bounds__(256) clk(float* out, unsigned long long* stamps, int iters) {
    unsigned long long c0 = clock64(), w0 = wall_clock64();
    float a = threadIdx.x * 1e-3f, b = 1.0001f, c = 0.9999f, d = 0.5f;
    for (int i = 0; i < iters; ++i) {
        a = fmaf(a, b, c); d = fmaf(d, c, b); a = fmaf(a, c, d); d = fmaf(d, b, a);
    }
    __syncthreads();
    unsigned long long c1 = clock64(), w1 = wall_clock64();
    if (threadIdx.x == 0) {
        stamps[2 * blockIdx.x] = c1 - c0;
        stamps[2 * blockIdx.x + 1] = w1 - w0;
    }
    if (a + d == 12345.f) out[blockIdx.x] = a;
}

// The same stamps around a dependent chain of bf16 MFMAs (4 accumulators): a power-hungry dispatch.
typedef __attribute__((__vector_size__(8 * sizeof(short)))) short bf16x8;
typedef __attribute__((__vector_size__(16 * sizeof(float)))) float f32x16;
extern "C" __global__ void __launch_bounds__(256) clk_mfma(float* out, unsigned long long* stamps, int iters) {
    unsigned long long c0 = clock64(), w0 = wall_clock64();
    bf16x8 a, b;
    for (int i = 0; i < 8; ++i) { a[i] = (short)(0x3f80 + threadIdx.x % 7); b[i] = (short)(0x3f00 + i); }
    f32x16 c0v = {}, c1v = {}, c2v = {}, c3v = {};
    for (int i = 0; i < iters; ++i) {
        c0v = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c0v, 0, 0, 0);
        c1v = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c1v, 0, 0, 0);
        c2v = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c2v, 0, 0, 0);
        c3v = __builtin_amdgcn_mfma_f32_32x32x16_bf16(a, b, c3v, 0, 0, 0);
    }
    __syncthreads();
    unsigned long long c1 = clock64(), w1 = wall_clock64();
    if (threadIdx.x == 0) {
        stamps[2 * blockIdx.x] = c1 - c0;
        stamps[2 * blockIdx.x + 1] = w1 - w0;
    }
    float s = 0.f;
    for (int i = 0; i < 16; ++i) s += c0v[i] + c1v[i] + c2v[i] + c3v[i];
    if (s == 12345.f) out[blockIdx.x] = s;
}

// E1 arms: bf16 (as 16-bit words) copy and transpose of an R x C row-major matrix, HIP. Workgroups of 256 threads.
#include <hip/hip_runtime.h>
typedef unsigned short u16;

// copy, direct: one 16-byte load and one 16-byte store per thread
extern "C" __global__ __launch_bounds__(256) void copy_direct(const uint4* __restrict__ x, uint4* __restrict__ y) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    y[i] = x[i];
}

// copy through LDS, same layout: 16-byte load -> LDS -> barrier -> 16-byte read back of the same slot -> store
extern "C" __global__ __launch_bounds__(256) void copy_lds(const uint4* __restrict__ x, uint4* __restrict__ y) {
    __shared__ uint4 t[256];
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    t[threadIdx.x] = x[i];
    __syncthreads();
    y[i] = t[threadIdx.x];
}

// transpose, naive: 16-byte load of 8 elements of a row, 8 two-byte stores into 8 output rows
extern "C" __global__ __launch_bounds__(256) void tr_naive(const uint4* __restrict__ x, u16* __restrict__ y, int R, int C) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;  // 16-byte chunk index
    const int cpr = C / 8;
    const long long r = i / cpr;
    const int c0 = (int)(i % cpr) * 8;
    uint4 v = x[i];
    const u16* e = reinterpret_cast<const u16*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[(long long)(c0 + j) * R + r] = e[j];
}

// transpose through a 64x64 LDS tile, 16-byte chunks XOR-swizzled by (row / 8) % 8: 16-byte loads and stores,
// 2-byte LDS reads down a column, no bank conflict
extern "C" __global__ __launch_bounds__(256) void tr_lds(const uint4* __restrict__ x, uint4* __restrict__ y, int R, int C) {
    __shared__ uint4 t[64 * 8];
    const int tilesC = C / 64;
    const long long r0 = (long long)(blockIdx.x / tilesC) * 64;
    const long long c0 = (long long)(blockIdx.x % tilesC) * 64;
    const int tid = threadIdx.x;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = tid / 8 + 32 * h, ch = tid % 8;
        t[r * 8 + (ch ^ ((r / 8) % 8))] = x[((r0 + r) * C + c0) / 8 + ch];
    }
    __syncthreads();
    const u16* s = reinterpret_cast<const u16*>(t);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int c = tid / 8 + 32 * h, k = tid % 8;  // output row c (input column), input rows 8k..8k+7
        uint4 o;
        u16* e = reinterpret_cast<u16*>(&o);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = 8 * k + j;
            e[j] = s[(r * 8 + ((c / 8) ^ ((r / 8) % 8))) * 8 + c % 8];
        }
        y[((c0 + c) * R + r0) / 8 + k] = o;
    }
}

// transpose in registers: each thread an 8x8 block, 8 16-byte loads, transposed in registers, 8 16-byte stores
extern "C" __global__ __launch_bounds__(256) void tr_reg(const uint4* __restrict__ x, uint4* __restrict__ y, int R, int C) {
    const long long b = (long long)blockIdx.x * 256 + threadIdx.x;  // 8x8 block index, consecutive along columns
    const int bpr = C / 8;
    const long long br = b / bpr;
    const int bc = (int)(b % bpr);
    uint4 in[8], out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) in[j] = x[((br * 8 + j) * C) / 8 + bc];
    const u16* e = reinterpret_cast<const u16*>(in);
    u16* o = reinterpret_cast<u16*>(out);
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[a * 8 + j] = e[j * 8 + a];
#pragma unroll
    for (int a = 0; a < 8; ++a) y[(((long long)bc * 8 + a) * R) / 8 + br] = out[a];
}

// transpose, naive with coalesced stores: consecutive threads take consecutive input rows; a 16-byte load of 8
// elements of the row (one per thread, rows apart), 8 two-byte stores that are contiguous across the wave
extern "C" __global__ __launch_bounds__(256) void tr_naive_cst(const uint4* __restrict__ x, u16* __restrict__ y, int R, int C) {
    const long long i = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long r = i % R;
    const long long c0 = (i / R) * 8;
    uint4 v = x[(r * C + c0) / 8];
    const u16* e = reinterpret_cast<const u16*>(&v);
#pragma unroll
    for (int j = 0; j < 8; ++j) y[(c0 + j) * R + r] = e[j];
}

// transpose in registers, wave-tiled: a wave owns a 64x64 tile as 8x8 blocks of 8x8, lane = (block row, block col);
// loads: 8 lanes read 128 contiguous bytes of an input row; stores: 8 lanes write 128 contiguous bytes of an output row
extern "C" __global__ __launch_bounds__(256) void tr_reg_wave(const uint4* __restrict__ x, uint4* __restrict__ y, int R, int C) {
    const long long g = (long long)blockIdx.x * 256 + threadIdx.x;
    const long long w = g / 64;
    const int l = (int)(g % 64);
    const int tilesC = C / 64;
    const long long tr = w / tilesC, tc = w % tilesC;
    const int br = l / 8, bc = l % 8;
    uint4 in[8], out[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) in[j] = x[((tr * 64 + br * 8 + j) * C) / 8 + tc * 8 + bc];
    const u16* e = reinterpret_cast<const u16*>(in);
    u16* o = reinterpret_cast<u16*>(out);
#pragma unroll
    for (int a = 0; a < 8; ++a)
#pragma unroll
        for (int j = 0; j < 8; ++j) o[a * 8 + j] = e[j * 8 + a];
#pragma unroll
    for (int a = 0; a < 8; ++a) y[((tc * 64 + bc * 8 + a) * R) / 8 + tr * 8 + br] = out[a];
}

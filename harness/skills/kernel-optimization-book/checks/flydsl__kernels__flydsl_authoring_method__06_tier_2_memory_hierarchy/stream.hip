// E3 arms: a streaming sum of fp32 with 16-byte loads, grid-stride, U loads per thread per trip, F FMAs per value.
// P=0: each trip loads then consumes (rolled loop, so the trip waits for its loads: vmcnt(0)).
// P=1: the next trip's loads are issued before the current trip's values are consumed (carried in registers, copied
// to the current buffer at the end of the trip: the copy waits vmcnt(0)). P=2: two buffers in turn, no copy (trips even).
// Occupancy is set from the host: grid = 256 CUs x W workgroups of 4 waves, and dynamic LDS that fits only W per CU.
#include <hip/hip_runtime.h>

template <int F>
__device__ __forceinline__ float consume(uint4 v, float acc) {
    float f[4] = {__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w)};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float y = f[j];
#pragma unroll
        for (int k = 0; k < F; ++k) y = fmaf(y, 0.999f, 1e-7f);
        acc += y;
    }
    return acc;
}

template <int U, int F, int P>
__device__ void ssum(const uint4* __restrict__ x, float* __restrict__ out, long long n4) {
    extern __shared__ float lds[];
    const long long stride = (long long)gridDim.x * blockDim.x;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long trips = n4 / (stride * U);
    float acc = 0.f;
    if constexpr (P == 0) {
#pragma unroll 1
        for (long long t = 0; t < trips; ++t) {
            uint4 v[U];
#pragma unroll
            for (int u = 0; u < U; ++u) v[u] = x[i + (t * U + u) * stride];
#pragma unroll
            for (int u = 0; u < U; ++u) acc = consume<F>(v[u], acc);
        }
    } else if constexpr (P == 2) {
        // two buffers in turn, the loop unrolled by two: no register copy, so no wait for the loads in flight
        uint4 a[U], b[U];
#pragma unroll
        for (int u = 0; u < U; ++u) a[u] = x[i + u * stride];
#pragma unroll 1
        for (long long t = 0; t + 2 < trips; t += 2) {
#pragma unroll
            for (int u = 0; u < U; ++u) b[u] = x[i + ((t + 1) * U + u) * stride];
#pragma unroll
            for (int u = 0; u < U; ++u) acc = consume<F>(a[u], acc);
#pragma unroll
            for (int u = 0; u < U; ++u) a[u] = x[i + ((t + 2) * U + u) * stride];
#pragma unroll
            for (int u = 0; u < U; ++u) acc = consume<F>(b[u], acc);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) b[u] = x[i + ((trips - 1) * U + u) * stride];
#pragma unroll
        for (int u = 0; u < U; ++u) acc = consume<F>(a[u], acc);
#pragma unroll
        for (int u = 0; u < U; ++u) acc = consume<F>(b[u], acc);
    } else {
        uint4 cur[U];
#pragma unroll
        for (int u = 0; u < U; ++u) cur[u] = x[i + u * stride];
#pragma unroll 1
        for (long long t = 0; t + 1 < trips; ++t) {
            uint4 nxt[U];
#pragma unroll
            for (int u = 0; u < U; ++u) nxt[u] = x[i + ((t + 1) * U + u) * stride];
#pragma unroll
            for (int u = 0; u < U; ++u) acc = consume<F>(cur[u], acc);
#pragma unroll
            for (int u = 0; u < U; ++u) cur[u] = nxt[u];
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc = consume<F>(cur[u], acc);
    }
    if (acc == -12345.f) lds[threadIdx.x] = acc;  // keeps the LDS allocation honest; never true for this data
    out[i] = acc;
}

#define ARM(U, F, P) \
    extern "C" __global__ __launch_bounds__(256) void ssum_u##U##_f##F##_p##P(const uint4* x, float* out, long long n4) { \
        ssum<U, F, P>(x, out, n4); }
ARM(1, 0, 0) ARM(1, 0, 1) ARM(4, 0, 0) ARM(4, 0, 1)
ARM(1, 8, 0) ARM(1, 8, 1) ARM(4, 8, 0) ARM(4, 8, 1)
ARM(1, 0, 2) ARM(4, 0, 2) ARM(1, 8, 2) ARM(4, 8, 2)

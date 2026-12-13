// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// The row argmax of logits split by vocabulary over the TP ranks (dspark_verify_logits.shard_argmax) in one launch:
// a CTA a row takes its shard's best (value, index) in torch.argmax's order, puts it to every rank's exchange buffer
// tagged with the row's call count, then takes the best of the ranks' -- every rank the same index, no collective.
#include <climits>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#ifndef C10_HIP_KERNEL_LAUNCH_CHECK
#define C10_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#endif

namespace {

using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int THREADS  = 1024;
constexpr int WAVE     = 64;
constexpr int PER      = 4; // 16-byte vectors a thread loads at once: a batch of THREADS * PER * 8 columns
constexpr int MAX_TP   = 8;
constexpr int MAX_ROWS = 512;
// a rank's exchange buffer: [row MAX_ROWS][call parity 2][source rank MAX_TP] packets of 16 B
// (_shard_argmax_hip.py's EXCHANGE_BYTES)

struct Params {
    const uint16_t *x; // [rows, >= valid] bf16, row r at x + r * sx
    int64_t         sx;
    int             valid, start, rank, tp;
    int64_t        *out;   // [rows]
    int            *calls; // [MAX_ROWS] a row's launches so far
    void           *recv[MAX_TP];
    uint64_t        deadline_ticks;
};

// torch.argmax's order, as SGLang's row_argmax keeps it: a NaN first, then the greater value, then the lower index
__device__ inline void keep(float &v, int &i, float v2, int i2) {
    const bool n = v != v, n2 = v2 != v2;
    if ((n2 && !n) || (n2 == n && (v2 > v || ((v2 == v || n2) && i2 < i)))) {
        v = v2, i = i2;
    }
}

__device__ inline float bf16_lo(uint32_t w) { return __builtin_bit_cast(float, w << 16); }
__device__ inline float bf16_hi(uint32_t w) { return __builtin_bit_cast(float, w & 0xFFFF0000u); }

// system scope, not nontemporal: a nontemporal packet crosses the link ~2 us later (markov.hip)
__device__ inline void put(uint32x4 *ptr, uint32x4 val) {
    asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1\n\ts_nop 1" ::"v"(ptr), "v"(val) : "memory");
}

__device__ inline uint32x4 get(const uint32x4 *ptr) {
    uint32x4 val;
    asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)" : "=v"(val) : "v"(ptr) : "memory");
    return val;
}

// a peer's packet of this call; past the deadline the launch traps, stopping this rank's step
__device__ inline uint32x4 poll(const uint32x4 *src, uint32_t tag, uint64_t deadline) {
    uint64_t t0 = 0;
    for (int n = 1;; ++n) {
        const uint32x4 pk = get(src);
        if (pk.w == tag) {
            return pk;
        }
        __builtin_amdgcn_s_sleep(2);
        if (n % 1024 == 0) {
            const uint64_t now = __builtin_amdgcn_s_memrealtime();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > deadline) {
                __builtin_trap();
            }
        }
    }
}

__global__ __launch_bounds__(THREADS) void shard_argmax_kernel(const Params p) {
    __shared__ float wbest[THREADS / WAVE];
    __shared__ int   widx[THREADS / WAVE];
    const int        row = blockIdx.x, tid = threadIdx.x, wave = tid / WAVE, wl = tid % WAVE;
    const uint32_t   tag = static_cast<uint32_t>(p.calls[row]) + 1;
    const uint32x4  *xr  = reinterpret_cast<const uint32x4 *>(p.x + row * p.sx);
    const int        nvec = (p.valid + 7) / 8;
    float            best = -INFINITY;
    int              bi   = INT_MAX;
    for (int b0 = 0; b0 < nvec; b0 += THREADS * PER) {
        uint32x4 v[PER];
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int at = b0 + k * THREADS + tid;
            v[k]         = at < nvec ? xr[at] : uint32x4{0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u, 0xFF80FF80u};
        }
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int c0 = (b0 + k * THREADS + tid) * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = c0 + 2 * j;
                if (c < p.valid) {
                    keep(best, bi, bf16_lo(v[k][j]), c);
                }
                if (c + 1 < p.valid) {
                    keep(best, bi, bf16_hi(v[k][j]), c + 1);
                }
            }
        }
    }
#pragma unroll
    for (int m = WAVE / 2; m > 0; m /= 2) {
        keep(best, bi, __shfl_xor(best, m, WAVE), __shfl_xor(bi, m, WAVE));
    }
    if (wl == 0) {
        wbest[wave] = best, widx[wave] = bi;
    }
    __syncthreads();
    if (wave != 0) {
        return;
    }
    best = wl < THREADS / WAVE ? wbest[wl] : -INFINITY;
    bi   = wl < THREADS / WAVE ? widx[wl] : INT_MAX;
#pragma unroll
    for (int m = THREADS / WAVE / 2; m > 0; m /= 2) {
        keep(best, bi, __shfl_xor(best, m, WAVE), __shfl_xor(bi, m, WAVE));
    }
    best = __shfl(best, 0, WAVE), bi = __shfl(bi, 0, WAVE);
    const int slot = (row * 2 + static_cast<int>(tag % 2)) * MAX_TP;
    if (wl < p.tp) {
        const uint32_t gi = bi == INT_MAX ? static_cast<uint32_t>(INT_MAX) : static_cast<uint32_t>(bi + p.start);
        put(static_cast<uint32x4 *>(p.recv[wl]) + slot + p.rank,
            uint32x4{__builtin_bit_cast(uint32_t, best), gi, 0, tag});
    }
    float top = -INFINITY;
    int   ti  = INT_MAX;
    if (wl < p.tp) {
        const uint32x4 pk = poll(static_cast<const uint32x4 *>(p.recv[p.rank]) + slot + wl, tag, p.deadline_ticks);
        top = __builtin_bit_cast(float, pk.x), ti = static_cast<int>(pk.y);
    }
#pragma unroll
    for (int m = MAX_TP / 2; m > 0; m /= 2) {
        keep(top, ti, __shfl_xor(top, m, WAVE), __shfl_xor(ti, m, WAVE));
    }
    if (wl == 0) {
        p.out[row]   = ti;
        p.calls[row] = static_cast<int>(tag);
    }
}

void shard_argmax(const at::Tensor &x, int64_t valid, int64_t start, at::Tensor &out, at::Tensor &calls,
                  const at::Tensor &peers, int64_t rank, double deadline_s) {
    const int64_t rows = x.size(0);
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16 && x.stride(1) == 1 && x.stride(0) % 8 == 0 &&
                    reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "x [rows, width] bf16, its rows 16-byte aligned");
    TORCH_CHECK(rows >= 1 && rows <= MAX_ROWS, "1 .. ", MAX_ROWS, " rows");
    TORCH_CHECK(valid >= 0 && valid <= x.size(1) && start >= 0 && start + valid < INT_MAX, "valid columns");
    TORCH_CHECK(out.device() == x.device() && out.scalar_type() == at::kLong && out.is_contiguous() &&
                    out.numel() >= rows,
                "out [rows] int64");
    TORCH_CHECK(calls.device() == x.device() && calls.scalar_type() == at::kInt && calls.is_contiguous() &&
                    calls.numel() >= MAX_ROWS,
                "calls [", MAX_ROWS, "] int32");
    const int64_t tp = peers.numel();
    TORCH_CHECK(peers.device().is_cpu() && peers.scalar_type() == at::kLong && tp >= 1 && tp <= MAX_TP &&
                    rank >= 0 && rank < tp,
                "peers: every rank's exchange buffer (int64, host)");
    Params p{};
    p.x     = static_cast<const uint16_t *>(x.data_ptr());
    p.sx    = x.stride(0);
    p.valid = static_cast<int>(valid);
    p.start = static_cast<int>(start);
    p.rank  = static_cast<int>(rank);
    p.tp    = static_cast<int>(tp);
    p.out   = out.data_ptr<int64_t>();
    p.calls = calls.data_ptr<int>();
    for (int r = 0; r < p.tp; ++r) {
        p.recv[r] = reinterpret_cast<void *>(peers.data_ptr<int64_t>()[r]);
    }
    p.deadline_ticks = static_cast<uint64_t>(deadline_s * 1e8); // the 100 MHz realtime clock
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.device().index()).stream();
    shard_argmax_kernel<<<rows, THREADS, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

} // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("shard_argmax(Tensor x, int valid, int start, Tensor(a!) out, Tensor(b!) calls, Tensor peers, int rank, "
          "float deadline_s) -> ()");
    m.impl("shard_argmax", at::kCUDA, &shard_argmax);
}

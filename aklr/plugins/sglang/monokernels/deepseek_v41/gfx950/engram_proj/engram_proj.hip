// SPDX-License-Identifier: MIT
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// Every Engram layer's wkv projection of a step's staged rows in one launch (spec.py ``_engram_kv``), after
// ROCm/ATOM's v41_engram projection: each rank its 1 / TP of the output columns (its rows of the fp8 weight, the
// MXFP8 32x32 block scales applied as it widens to bf16) times the layer's bf16 rows on the bf16 MFMA, f32 sums,
// each CTA's bf16 columns put straight to every rank's exchange buffer, then a flag; CTA 0 waits for every flag.
// In place of the MXFP8 quant, the GEMM over both layers' slices, the all-gather and the diagonal copy.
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

using u32x4  = uint32_t __attribute__((ext_vector_type(4)));
using f32x4  = float __attribute__((ext_vector_type(4)));
using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));

constexpr int THREADS  = 512;
constexpr int WAVES    = THREADS / 64;
constexpr int CHUNKS   = 12; // a wave's 64-column chunks of K: K = WAVES * CHUNKS * 64
constexpr int MAX_TP   = 8;
constexpr int MAX_CTAS = 1024;
constexpr int MAX_T    = 16; // a token a column of the 16x16 MFMA
// a rank's exchange buffer: flags [source rank MAX_TP][CTA MAX_CTAS] u32, then kv [L][T][tp * n] bf16
// (engram_proj/__init__.py's HEADER)
constexpr int HEADER = MAX_TP * MAX_CTAS * 4;

struct Params {
    const uint16_t *x;  // [L, T, K] bf16 rows
    const uint8_t  *w;  // [L * n, K] e4m3 (aiter's (16, 16) preshuffle where shuffled)
    const uint8_t  *ws; // [L * n / 32, K / 32] e8m0
    int             K, n, T, rank, tp, ctas;
    int            *calls; // [1] launches so far
    char           *recv[MAX_TP];
    uint64_t        deadline_ticks;
    int             dbg; // TMP-EG
};

// system scope, not nontemporal: a nontemporal store crosses the link ~2 us later (markov.hip)
__device__ inline void put32(void *ptr, uint32_t v) {
    asm volatile("global_store_dword %0, %1, off sc0 sc1" ::"v"(ptr), "v"(v) : "memory");
}

__device__ inline void put128(void *ptr, u32x4 v) {
    asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1" ::"v"(ptr), "v"(v) : "memory");
}

__device__ inline uint32_t get32(const void *ptr) {
    uint32_t v;
    asm volatile("global_load_dword %0, %1, off sc0 sc1\n\ts_waitcnt vmcnt(0)" : "=v"(v) : "v"(ptr) : "memory");
    return v;
}

// 16 B of row ``row`` at column ``col`` (col % 16 == 0) of an e4m3 [N, K] weight: row-major, or aiter's
// (16, 16) preshuffle, [N / 16, K / 32, 2, 16 rows, 16 B] (gemv.py's w_offset)
template <bool SHUFFLED> __device__ inline int64_t w_offset(int row, int K, int col) {
    if constexpr (SHUFFLED) {
        const int q = col / 16;
        return static_cast<int64_t>(row / 16) * (16 * K) + (q / 2) * 512 + (q % 2) * 256 + (row % 16) * 16;
    } else {
        return static_cast<int64_t>(row) * K + col;
    }
}

__device__ inline uint32_t f32_bits_bf16(float f) { return __builtin_bit_cast(uint32_t, f) >> 16; }

// four e4m3 in ``word`` times the block's 2^(e - 127), each exact in bf16: two packed bf16 pairs
__device__ inline void widen4(uint32_t word, float s, uint32_t &lo, uint32_t &hi) {
    const auto a = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(word), false);
    const auto b = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(word), true);
    lo = f32_bits_bf16(a[0] * s) | (f32_bits_bf16(a[1] * s) << 16);
    hi = f32_bits_bf16(b[0] * s) | (f32_bits_bf16(b[1] * s) << 16);
}

__device__ inline bf16x8 as_bf16x8(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return __builtin_bit_cast(bf16x8, u32x4{a, b, c, d});
}

__device__ inline uint32_t bf16_rne(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}

// CTA b: RG row groups of 16 output columns (one layer's), K split over the waves
template <int RG, bool SHUFFLED> __global__ __launch_bounds__(THREADS) void engram_proj_kernel(const Params p) {
    __shared__ f32x4 red[RG][WAVES][64];
    const int        tid = threadIdx.x, lane = tid % 64, b = blockIdx.x;
    const int        wave = __builtin_amdgcn_readfirstlane(tid / 64);
    const int        g = lane / 16, r = lane % 16; // the MFMA's k group; A's row and B's token
    const uint32_t   tag = static_cast<uint32_t>(p.calls[0]) + 1;
    const int        rg0 = b * RG, layer = rg0 * 16 / p.n;
    const int        kw = wave * CHUNKS * 64;
    // this lane's token's columns of K (zero past T): the B operand, every row group the same
    u32x4            xb[CHUNKS][2];
    const u32x4     *xr = reinterpret_cast<const u32x4 *>(p.x + (static_cast<int64_t>(layer) * p.T + r) * p.K);
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int col = kw + 64 * c + 16 * g;
        if (r < p.T) {
            xb[c][0] = xr[col / 8];
            xb[c][1] = xr[col / 8 + 1];
        } else {
            xb[c][0] = xb[c][1] = u32x4{0, 0, 0, 0};
        }
    }
    const int kg = p.K / 32;
    if (!(p.dbg & 8)) // TMP-EG
#pragma unroll
    for (int i = 0; i < RG; ++i) {
        const int row0 = (rg0 + i) * 16;
        u32x4     wa[CHUNKS];
        uint32_t  sc[CHUNKS];
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const int col = kw + 64 * c + 16 * g;
            wa[c] = __builtin_nontemporal_load(
                reinterpret_cast<const u32x4 *>(p.w + w_offset<SHUFFLED>(row0 + r, p.K, col)));
            sc[c] = p.ws[(row0 / 32) * kg + col / 32];
        }
        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
        if (p.dbg & 16) { // TMP-EG: the loads alone
            uint32_t z = 0;
#pragma unroll
            for (int c = 0; c < CHUNKS; ++c) {
                z ^= wa[c][0] ^ wa[c][1] ^ wa[c][2] ^ wa[c][3] ^ sc[c];
            }
            acc[0] = __builtin_bit_cast(float, z);
            red[i][wave][lane] = acc;
            continue;
        }
#pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            const float s = __builtin_bit_cast(float, sc[c] << 23);
            uint32_t    a0, a1, a2, a3, a4, a5, a6, a7;
            widen4(wa[c][0], s, a0, a1);
            widen4(wa[c][1], s, a2, a3);
            widen4(wa[c][2], s, a4, a5);
            widen4(wa[c][3], s, a6, a7);
            acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(as_bf16x8(a0, a1, a2, a3),
                                                          __builtin_bit_cast(bf16x8, xb[c][0]), acc, 0, 0, 0);
            acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(as_bf16x8(a4, a5, a6, a7),
                                                          __builtin_bit_cast(bf16x8, xb[c][1]), acc, 0, 0, 0);
        }
        red[i][wave][lane] = acc; // rows 4 g .. 4 g + 3 of token r
    }
    __syncthreads();
    // 16 B a thread: columns 8 h .. 8 h + 7 of row group i for token t to every rank; a token's columns of the
    // CTA contiguous
    const int  items = RG * 2 * p.T;
    const int  cols = p.tp * p.n, c0 = rg0 * 16 - layer * p.n;
    const auto base = static_cast<int64_t>(layer) * p.T * cols + static_cast<int64_t>(p.rank) * p.n + c0;
    for (int it = tid; it < items; it += THREADS) {
        const int t = it / (RG * 2), i = it % (RG * 2) / 2, h = it % 2;
        f32x4     s0 = {0.f, 0.f, 0.f, 0.f}, s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wv = 0; wv < WAVES; ++wv) {
            s0 += red[i][wv][16 * (2 * h) + t];
            s1 += red[i][wv][16 * (2 * h + 1) + t];
        }
        const u32x4 v = {bf16_rne(s0[0]) | (bf16_rne(s0[1]) << 16), bf16_rne(s0[2]) | (bf16_rne(s0[3]) << 16),
                         bf16_rne(s1[0]) | (bf16_rne(s1[1]) << 16), bf16_rne(s1[2]) | (bf16_rne(s1[3]) << 16)};
        const int64_t at = HEADER + 2 * (base + static_cast<int64_t>(t) * cols + i * 16 + 8 * h);
        if (p.dbg & 1) { // TMP-EG
            put128(p.recv[p.rank] + at, v);
        } else
        for (int d = 0; d < p.tp; ++d) {
            put128(p.recv[d] + at, v);
        }
    }
    if (p.dbg & 4) return; // TMP-EG
    // the stores are system scope to uncached memory: landed once counted (index_exchange's tags)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (tid < p.tp) {
        put32(p.recv[tid] + (p.rank * MAX_CTAS + b) * 4, tag);
    }
    if (b != 0 || (p.dbg & 2)) { // TMP-EG
        return;
    }
    // CTA 0: every rank's every CTA's flag in this rank's buffer; past the deadline the launch traps
    const int flags = p.tp * p.ctas;
    for (int f = tid; f < flags; f += THREADS) {
        const char *at = p.recv[p.rank] + ((f / p.ctas) * MAX_CTAS + f % p.ctas) * 4;
        uint64_t    t0 = 0;
        for (int k = 1; get32(at) != tag; ++k) {
            __builtin_amdgcn_s_sleep(2);
            if (k % 1024 == 0) {
                const uint64_t now = __builtin_amdgcn_s_memrealtime();
                if (t0 == 0) {
                    t0 = now;
                } else if (now - t0 > p.deadline_ticks) {
                    __builtin_trap();
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        p.calls[0] = static_cast<int>(tag);
    }
}

template <int RG> void launch(const Params &p, bool shuffled, hipStream_t stream) {
    if (shuffled) {
        engram_proj_kernel<RG, true><<<p.ctas, THREADS, 0, stream>>>(p);
    } else {
        engram_proj_kernel<RG, false><<<p.ctas, THREADS, 0, stream>>>(p);
    }
}

void engram_proj(const at::Tensor &x, const at::Tensor &w, const at::Tensor &ws, bool shuffled, at::Tensor &calls,
                 const at::Tensor &peers, int64_t rank, int64_t rg, double deadline_s, int64_t dbg) {
    TORCH_CHECK(x.dim() == 3 && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "x [L, T, K] bf16");
    const int64_t L = x.size(0), T = x.size(1), K = x.size(2);
    TORCH_CHECK(T >= 1 && T <= MAX_T, "1 .. ", MAX_T, " rows");
    TORCH_CHECK(K == WAVES * CHUNKS * 64, "K: ", WAVES * CHUNKS * 64);
    TORCH_CHECK(w.dim() == 2 && w.element_size() == 1 && w.is_contiguous() && w.size(1) == K && w.size(0) % L == 0,
                "w [L n, K] e4m3");
    const int64_t n = w.size(0) / L;
    TORCH_CHECK(n % (16 * rg) == 0 && n % 32 == 0, "n: whole row groups a CTA");
    TORCH_CHECK(ws.element_size() == 1 && ws.is_contiguous() && ws.numel() == w.size(0) / 32 * (K / 32),
                "ws [L n / 32, K / 32] e8m0");
    const int64_t tp = peers.numel();
    TORCH_CHECK(peers.device().is_cpu() && peers.scalar_type() == at::kLong && tp >= 1 && tp <= MAX_TP &&
                    rank >= 0 && rank < tp,
                "peers: every rank's exchange buffer (int64, host)");
    TORCH_CHECK(calls.scalar_type() == at::kInt && calls.numel() >= 1, "calls [1] int32");
    Params p{};
    p.x    = static_cast<const uint16_t *>(x.data_ptr());
    p.w    = static_cast<const uint8_t *>(w.data_ptr());
    p.ws   = static_cast<const uint8_t *>(ws.data_ptr());
    p.K    = static_cast<int>(K);
    p.n    = static_cast<int>(n);
    p.T    = static_cast<int>(T);
    p.rank = static_cast<int>(rank);
    p.tp   = static_cast<int>(tp);
    p.ctas = static_cast<int>(w.size(0) / (16 * rg));
    TORCH_CHECK(p.ctas <= MAX_CTAS, "at most ", MAX_CTAS, " CTAs");
    p.calls = calls.data_ptr<int>();
    for (int r = 0; r < p.tp; ++r) {
        p.recv[r] = reinterpret_cast<char *>(peers.data_ptr<int64_t>()[r]);
    }
    p.deadline_ticks = static_cast<uint64_t>(deadline_s * 1e8); // the 100 MHz realtime clock
    p.dbg = static_cast<int>(dbg); // TMP-EG
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(x.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(x.device().index()).stream();
    switch (rg) {
    case 1: launch<1>(p, shuffled, stream); break;
    case 2: launch<2>(p, shuffled, stream); break;
    case 4: launch<4>(p, shuffled, stream); break;
    case 5: launch<5>(p, shuffled, stream); break;
    default: TORCH_CHECK(false, "rg: 1, 2, 4 or 5");
    }
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

} // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("engram_proj(Tensor x, Tensor w, Tensor ws, bool shuffled, Tensor(a!) calls, Tensor peers, int rank, "
          "int rg, float deadline_s, int dbg) -> ()");
    m.impl("engram_proj", at::kCUDA, &engram_proj);
}

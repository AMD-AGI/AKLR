// SPDX-License-Identifier: Apache-2.0
// Adapted from AKLR (https://github.com/AMD-AGI/AKLR, MIT, Copyright (C) 2025-2026 Advanced Micro Devices, Inc.).
// A sampled DSpark draft's Markov step on this rank's vocab shard as SGLang's MarkovSampleStep: the bias GEMV, the
// Philox Gumbel-max scores and the shard's bests (step), then the ranks' bests swapped through peer buffers (finish).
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

using bfloat16 = __bf16;
using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));

constexpr int DIM           = 256;
constexpr int THREADS       = 256;
constexpr int ROW_LANES     = 16; // a vocab row's DIM by 16 lanes, 16 values each
constexpr int ROWS_PER_PASS = THREADS / ROW_LANES;
constexpr int PASSES        = 4;
constexpr int BLOCK_ROWS    = ROWS_PER_PASS * PASSES;
constexpr int FINISH        = 512;
constexpr int MAX_SEQ       = 4;
constexpr int MAX_TP        = 8;
constexpr int SLOTS         = 16; // a sequence's packets: two halves by call parity, a rank's slot in each
// the exchange buffer: every sequence's slots, 16 B each (markov.py's EXCHANGE_BYTES)

struct Params {
    const bfloat16 *logits; // this step's base logits, sequence s's row at logits + s * logits_stride
    int64_t         logits_stride;
    const bfloat16 *embed; // markov_w1 [vocab, DIM]
    const bfloat16 *head;  // this rank's markov_w2 rows [width, DIM]
    const int64_t  *anchor; // sequence s's at anchor[s * anchor_stride]
    int64_t         anchor_stride;
    float          *step_logits; // sequence s's row of this step at + s * sl_stride (null: none kept)
    int64_t         sl_stride;
    const float    *temps; // [nseq]
    const int64_t  *offset;
    uint32_t        key_lo, key_hi;
    int             vocab_start, width, padded, step, nseq, blocks, rank, tp, bump_offset;
    float          *part; // [nseq, blocks, 2]
    int64_t        *out;  // sequence s's token of this step at out[s * out_stride + step]
    int64_t         out_stride;
    int64_t        *tok;   // [nseq] the previous step's token
    int            *calls; // [nseq]
    void           *recv[MAX_TP];
    uint64_t        deadline_ticks;
};

__device__ inline void keep_best(float &v, int &i, float v2, int i2) {
    if (v2 > v || (v2 == v && i2 < i)) {
        v = v2, i = i2;
    }
}

__device__ inline float round_bf16(float x) { return static_cast<float>(static_cast<bfloat16>(x)); }

__device__ inline void load16f(const bfloat16 *src, float (&v)[16]) {
    bfloat16 b[16];
    *reinterpret_cast<uint4 *>(b)     = *reinterpret_cast<const uint4 *>(src);
    *reinterpret_cast<uint4 *>(b + 8) = *reinterpret_cast<const uint4 *>(src + 8);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        v[i] = static_cast<float>(b[i]);
    }
}

template <int WIDTH> __device__ inline float lane_sum(float v) {
#pragma unroll
    for (int m = WIDTH / 2; m > 0; m /= 2) {
        v += __shfl_xor(v, m, WIDTH);
    }
    return v;
}

// Philox4x32-10 (tl.philox's): the word k of the four
__device__ inline uint32_t philox_word(uint32_t k0, uint32_t k1, uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
                                       int k) {
#pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint32_t a0 = c0, a2 = c2;
        c0 = __umulhi(0xCD9E8D57u, a2) ^ c1 ^ k0;
        c2 = __umulhi(0xD2511F53u, a0) ^ c3 ^ k1;
        c1 = 0xCD9E8D57u * a2;
        c3 = 0xD2511F53u * a0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    return k == 0 ? c0 : k == 1 ? c1 : k == 2 ? c2 : c3;
}

__device__ inline float select_key(const Params &p, int seq, int v, float value) {
    const float t = p.temps[seq];
    float       key = value;
    if (t != 0.0f) {
        const uint32_t g = static_cast<uint32_t>(p.vocab_start + v);
        const uint32_t w = philox_word(p.key_lo, p.key_hi, g >> 2, static_cast<uint32_t>(seq),
                                       static_cast<uint32_t>(p.step), static_cast<uint32_t>(p.offset[0]),
                                       static_cast<int>(g & 3u));
        const float u = (static_cast<float>(w) + 0.5f) * 2.3283064365386963e-10f;
        key           = value / t - logf(-log1pf(-u));
    }
    return key != key ? INFINITY : key;
}

// the packets' cache policy at system scope; nontemporal ("nt") on these slows a peer hop by ~2 us
#ifndef MARKOV_CM_PEER
#define MARKOV_CM_PEER "sc0 sc1"
#endif
#ifndef MARKOV_CM_LOCAL
#define MARKOV_CM_LOCAL "sc0 sc1"
#endif
#ifndef MARKOV_POLL_SLEEP
#define MARKOV_POLL_SLEEP 2
#endif

__device__ inline void store_nt(uint32x4 *ptr, uint32x4 val) {
    asm volatile("global_store_dwordx4 %0, %1, off " MARKOV_CM_PEER "\n\ts_nop 1" ::"v"(ptr), "v"(val) : "memory");
}

__device__ inline void store_local(uint32x4 *ptr, uint32x4 val) {
    asm volatile("global_store_dwordx4 %0, %1, off " MARKOV_CM_LOCAL "\n\ts_nop 1" ::"v"(ptr), "v"(val) : "memory");
}

template <bool LOCAL = false> __device__ inline uint32x4 load_nt(const uint32x4 *ptr) {
    uint32x4 val;
    if constexpr (LOCAL) {
        asm volatile("global_load_dwordx4 %0, %1, off " MARKOV_CM_LOCAL "\n\ts_waitcnt vmcnt(0)"
                     : "=v"(val)
                     : "v"(ptr)
                     : "memory");
    } else {
        asm volatile("global_load_dwordx4 %0, %1, off " MARKOV_CM_PEER "\n\ts_waitcnt vmcnt(0)"
                     : "=v"(val)
                     : "v"(ptr)
                     : "memory");
    }
    return val;
}

// a peer's packet of this call; past the deadline the launch traps, stopping this rank's step
template <bool LOCAL = false> __device__ inline uint32x4 poll_tag(const uint32x4 *src, uint32_t tag, uint64_t deadline) {
    uint64_t t0 = 0;
    for (int n = 1;; ++n) {
        const uint32x4 pk = load_nt<LOCAL>(src);
        if (pk.w == tag) {
            return pk;
        }
        if constexpr (MARKOV_POLL_SLEEP > 0) {
            __builtin_amdgcn_s_sleep(MARKOV_POLL_SLEEP);
        }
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

// a block BLOCK_ROWS rows of the shard, held in registers, against every sequence in turn
__global__ __launch_bounds__(THREADS) void markov_sample_step_kernel(const Params p) {
    __shared__ float sv[BLOCK_ROWS];
    const int        lane = threadIdx.x % ROW_LANES, grp = threadIdx.x / ROW_LANES;
    float            e[16], h[PASSES][16];
    const auto prev_of = [&](int seq) { return p.step == 0 ? p.anchor[seq * p.anchor_stride] : p.tok[seq]; };
    load16f(p.embed + prev_of(0) * DIM + lane * 16, e);
#pragma unroll
    for (int ps = 0; ps < PASSES; ++ps) {
        const int v = blockIdx.x * BLOCK_ROWS + ps * ROWS_PER_PASS + grp;
        if (v < p.width) {
            load16f(p.head + static_cast<int64_t>(v) * DIM + lane * 16, h[ps]);
        }
    }
    for (int seq = 0; seq < p.nseq; ++seq) {
        if (seq > 0) {
            load16f(p.embed + prev_of(seq) * DIM + lane * 16, e);
        }
#pragma unroll
        for (int ps = 0; ps < PASSES; ++ps) {
            const int v   = blockIdx.x * BLOCK_ROWS + ps * ROWS_PER_PASS + grp;
            float     dot = 0.0f;
            if (v < p.width) {
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dot += e[i] * h[ps][i];
                }
            }
            dot = lane_sum<ROW_LANES>(dot);
            if (lane == 0) {
                sv[ps * ROWS_PER_PASS + grp] = dot;
            }
        }
        __syncthreads();
        // the first wave: a row a lane
        if (threadIdx.x < BLOCK_ROWS) {
            const int v    = blockIdx.x * BLOCK_ROWS + threadIdx.x;
            float     best = -INFINITY;
            int       bi   = INT_MAX;
            if (v < p.padded) {
                const float bias  = v < p.width ? round_bf16(sv[threadIdx.x]) : 0.0f;
                const float value = static_cast<float>(p.logits[seq * p.logits_stride + v]) + bias;
                if (p.step_logits != nullptr) {
                    p.step_logits[seq * p.sl_stride + v] = value;
                }
                if (v < p.width) {
                    best = select_key(p, seq, v, value);
                    bi   = v;
                }
            }
#pragma unroll
            for (int m = BLOCK_ROWS / 2; m > 0; m /= 2) {
                keep_best(best, bi, __shfl_xor(best, m, BLOCK_ROWS), __shfl_xor(bi, m, BLOCK_ROWS));
            }
            if (threadIdx.x == 0) {
                float *part = p.part + 2 * (static_cast<int64_t>(seq) * p.blocks + blockIdx.x);
                part[0]     = best;
                part[1]     = __int_as_float(bi);
            }
        }
        __syncthreads(); // sv free for the next sequence
    }
}

// a block a sequence: the shard's best, then the ranks' swapped
__global__ __launch_bounds__(FINISH) void markov_sample_finish_kernel(const Params p) {
    __shared__ float sv[FINISH];
    __shared__ int   si[FINISH];
    const int        seq  = blockIdx.x;
    const float     *part = p.part + 2 * static_cast<int64_t>(seq) * p.blocks;
    float            best = -INFINITY;
    int              bi   = INT_MAX;
    for (int b = threadIdx.x; b < p.blocks; b += FINISH) {
        keep_best(best, bi, part[2 * b], __float_as_int(part[2 * b + 1]));
    }
    sv[threadIdx.x] = best, si[threadIdx.x] = bi;
    __syncthreads();
    for (int half = FINISH / 2; half > 0; half /= 2) {
        if (threadIdx.x < half) {
            keep_best(sv[threadIdx.x], si[threadIdx.x], sv[threadIdx.x + half], si[threadIdx.x + half]);
        }
        __syncthreads();
    }
    if (threadIdx.x != 0) {
        return;
    }
    uint32_t call = static_cast<uint32_t>(p.calls[seq]) + 1;
    call          = call ? call : 1;
    const auto slot = [&](int src) { return seq * SLOTS + static_cast<int>(call % 2) * 8 + src; };
    const uint32x4 mine{__builtin_bit_cast(uint32_t, sv[0]), static_cast<uint32_t>(si[0] + p.vocab_start), 0, call};
    for (int r = 0; r < p.tp; ++r) {
        store_nt(static_cast<uint32x4 *>(p.recv[r]) + slot(p.rank), mine);
    }
    float   top = -INFINITY;
    int64_t tok = INT_MAX;
    for (int r = 0; r < p.tp; ++r) { // the best key, the lowest index (rank) on ties
        const uint32x4 pk = poll_tag(static_cast<const uint32x4 *>(p.recv[p.rank]) + slot(r), call, p.deadline_ticks);
        const float    v  = __builtin_bit_cast(float, pk.x);
        if (r == 0 || v > top) {
            top = v, tok = static_cast<int64_t>(pk.y);
        }
    }
    p.out[seq * p.out_stride + p.step] = tok;
    p.tok[seq]                         = tok;
    p.calls[seq]                       = static_cast<int>(call);
    if (p.bump_offset && seq == 0) { // the block's last step: every step kernel read the counter
        const_cast<int64_t *>(p.offset)[0] += 1;
    }
}

// ---------------------------------------------------------------- the whole block in one launch
// Every step of a block, one resident CTA a BLOCK_ROWS2 rows of the shard (its head rows held in registers across the
// steps). A step: each CTA's best a sequence as a tagged packet to this rank's part slots; CTA 0 (a wave a sequence)
// takes the shard's best of them and puts it to every rank's exchange slots (as the finish kernel); every CTA takes
// the ranks' bests alike, so each knows the step's token without another hop. The same arithmetic as the step and
// finish kernels: the same tokens, step logits and counters.
constexpr int PASSES2     = 8;
constexpr int BLOCK_ROWS2 = ROWS_PER_PASS * PASSES2;
constexpr int PART_POLLS  = 4; // a CTA 0 thread's part slots: up to THREADS * 4 CTAs
constexpr int WAVE        = 64;

struct BlockParams {
    const bfloat16 *logits; // the block's base logits: sequence s, step j at logits + s * l_seq + j * l_step
    int64_t         l_seq, l_step;
    const bfloat16 *embed;
    const bfloat16 *head;
    const int64_t  *anchor;
    int64_t         anchor_stride;
    float          *step_logits; // sequence s, step j at + s * sl_seq + j * sl_step (null: none kept)
    int64_t         sl_seq, sl_step;
    const float    *temps;
    int64_t        *offset;
    uint32_t        key_lo, key_hi;
    int             vocab_start, width, padded, gamma, nseq, blocks, rank, tp;
    uint32x4       *part; // this rank's uncached part slots [MAX_SEQ, blocks]
    int64_t        *out;  // sequence s's token of step j at out[s * out_stride + j]
    int64_t         out_stride;
    int64_t        *tok;
    int            *calls;
    void           *recv[MAX_TP];
    uint64_t        deadline_ticks;
};

__device__ inline uint32_t next_call(uint32_t c) {
    c += 1;
    return c ? c : 1;
}

__device__ inline float gumbel_log(const BlockParams &p, uint32_t off, int seq, int step, int v) {
    const uint32_t g = static_cast<uint32_t>(p.vocab_start + v);
    const uint32_t w = philox_word(p.key_lo, p.key_hi, g >> 2, static_cast<uint32_t>(seq), static_cast<uint32_t>(step),
                                   off, static_cast<int>(g & 3u));
    const float    u = (static_cast<float>(w) + 0.5f) * 2.3283064365386963e-10f;
    return logf(-log1pf(-u));
}

#ifdef MARKOV_STAMPS
__device__ uint64_t g_st[3 * 8 * 8]; // [cta: 0, 1, last][step][point]
#define STAMP(step, pt)                                                                                                \
    do {                                                                                                               \
        if (threadIdx.x == 0) {                                                                                        \
            const int cs_ = blockIdx.x == 0 ? 0 : blockIdx.x == 1 ? 1 : blockIdx.x == p.blocks - 1 ? 2 : -1;          \
            if (cs_ >= 0 && (step) < 8) {                                                                              \
                g_st[(cs_ * 8 + (step)) * 8 + (pt)] = __builtin_amdgcn_s_memrealtime();                                \
            }                                                                                                          \
        }                                                                                                              \
    } while (0)
#else
#define STAMP(step, pt)
#endif

__global__ __launch_bounds__(THREADS) void markov_sample_block_kernel(const BlockParams p) {
    __shared__ float   sv[BLOCK_ROWS2];
    __shared__ float   wbest[THREADS / WAVE];
    __shared__ int     widx[THREADS / WAVE];
    __shared__ int64_t prev[MAX_SEQ];
    __shared__ float   rbest[MAX_SEQ][THREADS / WAVE];
    __shared__ int     ridx[MAX_SEQ][THREADS / WAVE];
    const int          lane = threadIdx.x % ROW_LANES, grp = threadIdx.x / ROW_LANES;
    const int          wave = threadIdx.x / WAVE, wl = threadIdx.x % WAVE;
    const int          v     = blockIdx.x * BLOCK_ROWS2 + static_cast<int>(threadIdx.x);
    const bool         row   = threadIdx.x < BLOCK_ROWS2 && v < p.padded;
    const bool         keyed = threadIdx.x < BLOCK_ROWS2 && v < p.width;
    if (threadIdx.x < p.nseq) {
        prev[threadIdx.x] = p.anchor[threadIdx.x * p.anchor_stride];
    }
    float h[PASSES2][16];
#pragma unroll
    for (int ps = 0; ps < PASSES2; ++ps) {
        const int r = blockIdx.x * BLOCK_ROWS2 + ps * ROWS_PER_PASS + grp;
        if (r < p.width) {
            load16f(p.head + static_cast<int64_t>(r) * DIM + lane * 16, h[ps]);
        }
    }
    const uint32_t off = static_cast<uint32_t>(p.offset[0]);
    float          temp[MAX_SEQ], lg[MAX_SEQ], gl[MAX_SEQ];
    uint32_t       call[MAX_SEQ];
#pragma unroll
    for (int s = 0; s < MAX_SEQ; ++s) {
        if (s < p.nseq) {
            temp[s] = p.temps[s];
            call[s] = static_cast<uint32_t>(p.calls[s]);
            if (row) {
                lg[s] = static_cast<float>(p.logits[s * p.l_seq + v]);
            }
            if (keyed && temp[s] != 0.0f) {
                gl[s] = gumbel_log(p, off, s, 0, v);
            }
        }
    }
    const int tp_bits = __ffs(p.tp) - 1;
    for (int step = 0; step < p.gamma; ++step) {
#pragma unroll
        for (int s = 0; s < MAX_SEQ; ++s) {
            if (s < p.nseq) {
                call[s] = next_call(call[s]);
            }
        }
        __syncthreads(); // prev
        STAMP(step, 0);
#pragma unroll
        for (int seq = 0; seq < MAX_SEQ; ++seq) {
            if (seq >= p.nseq) {
                break;
            }
            float e[16];
            load16f(p.embed + prev[seq] * DIM + lane * 16, e);
#pragma unroll
            for (int ps = 0; ps < PASSES2; ++ps) {
                const int r   = blockIdx.x * BLOCK_ROWS2 + ps * ROWS_PER_PASS + grp;
                float     dot = 0.0f;
                if (r < p.width) {
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        dot += e[i] * h[ps][i];
                    }
                }
                dot = lane_sum<ROW_LANES>(dot);
                if (lane == 0) {
                    sv[ps * ROWS_PER_PASS + grp] = dot;
                }
            }
            __syncthreads();
            STAMP(step, 1);
            if (threadIdx.x < BLOCK_ROWS2) {
                float best = -INFINITY;
                int   bi   = INT_MAX;
                if (row) {
                    const float bias  = keyed ? round_bf16(sv[threadIdx.x]) : 0.0f;
                    const float value = lg[seq] + bias;
                    if (p.step_logits != nullptr) {
                        p.step_logits[seq * p.sl_seq + step * p.sl_step + v] = value;
                    }
                    if (keyed) {
                        float key = temp[seq] != 0.0f ? value / temp[seq] - gl[seq] : value;
                        best      = key != key ? INFINITY : key;
                        bi        = v;
                    }
                }
#pragma unroll
                for (int m = WAVE / 2; m > 0; m /= 2) {
                    keep_best(best, bi, __shfl_xor(best, m, WAVE), __shfl_xor(bi, m, WAVE));
                }
                if (wl == 0) {
                    wbest[wave] = best, widx[wave] = bi;
                }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                float best = wbest[0];
                int   bi   = widx[0];
#pragma unroll
                for (int w = 1; w < BLOCK_ROWS2 / WAVE; ++w) {
                    keep_best(best, bi, wbest[w], widx[w]);
                }
                store_local(p.part + seq * p.blocks + blockIdx.x,
                         uint32x4{__builtin_bit_cast(uint32_t, best), static_cast<uint32_t>(bi), 0, call[seq]});
            }
        }
        STAMP(step, 2);
        // the next step's base logits and noise, ahead of the wait
        if (step + 1 < p.gamma) {
#pragma unroll
            for (int s = 0; s < MAX_SEQ; ++s) {
                if (s < p.nseq) {
                    if (row) {
                        lg[s] = static_cast<float>(p.logits[s * p.l_seq + (step + 1) * p.l_step + v]);
                    }
                    if (keyed && temp[s] != 0.0f) {
                        gl[s] = gumbel_log(p, off, s, step + 1, v);
                    }
                }
            }
        }
        STAMP(step, 3);
        // CTA 0: the shard's best a sequence (a thread a CTA's packets, every load in flight at once), to every rank
        if (blockIdx.x == 0) {
#pragma unroll
            for (int seq = 0; seq < MAX_SEQ; ++seq) {
                if (seq >= p.nseq) {
                    break;
                }
                float best = -INFINITY;
                int   bi   = INT_MAX;
#pragma unroll
                for (int j = 0; j < PART_POLLS; ++j) {
                    const int b = static_cast<int>(threadIdx.x) + j * THREADS;
                    if (b < p.blocks) {
                        const uint32x4 pk =
                            poll_tag<true>(p.part + seq * p.blocks + b, call[seq], p.deadline_ticks);
                        keep_best(best, bi, __builtin_bit_cast(float, pk.x), static_cast<int>(pk.y));
                    }
                }
#pragma unroll
                for (int m = WAVE / 2; m > 0; m /= 2) {
                    keep_best(best, bi, __shfl_xor(best, m, WAVE), __shfl_xor(bi, m, WAVE));
                }
                if (wl == 0) {
                    rbest[seq][wave] = best, ridx[seq][wave] = bi;
                }
            }
            __syncthreads();
            STAMP(step, 4);
            if (static_cast<int>(threadIdx.x) < (p.nseq << tp_bits)) {
                const int seq = static_cast<int>(threadIdx.x) >> tp_bits, r = static_cast<int>(threadIdx.x) & (p.tp - 1);
                uint32_t  c   = 0;
#pragma unroll
                for (int s = 0; s < MAX_SEQ; ++s) {
                    c = s == seq ? call[s] : c;
                }
                float best = rbest[seq][0];
                int   bi   = ridx[seq][0];
#pragma unroll
                for (int w = 1; w < THREADS / WAVE; ++w) {
                    keep_best(best, bi, rbest[seq][w], ridx[seq][w]);
                }
                const uint32x4 mine{__builtin_bit_cast(uint32_t, best), static_cast<uint32_t>(bi + p.vocab_start), 0,
                                    c};
                store_nt(static_cast<uint32x4 *>(p.recv[r]) + seq * SLOTS + static_cast<int>(c % 2) * 8 + p.rank,
                         mine);
            }
            STAMP(step, 5);
        }
        // every CTA: the ranks' bests, the best key and the lowest rank on ties
        if (wave == 0) {
            const int seq = wl >> tp_bits, r = wl & (p.tp - 1);
            float     top = -INFINITY;
            int       rk  = INT_MAX;
            int64_t   t   = 0;
            if (seq < p.nseq) {
                uint32_t c = 0;
#pragma unroll
                for (int s = 0; s < MAX_SEQ; ++s) {
                    c = s == seq ? call[s] : c;
                }
                const uint32x4 pk = poll_tag(static_cast<const uint32x4 *>(p.recv[p.rank]) + seq * SLOTS +
                                                 static_cast<int>(c % 2) * 8 + r,
                                             c, p.deadline_ticks);
                top = __builtin_bit_cast(float, pk.x), rk = r, t = static_cast<int64_t>(pk.y);
            }
            STAMP(step, 6);
            for (int m = 1; m < p.tp; m *= 2) {
                const float   top2 = __shfl_xor(top, m, WAVE);
                const int     rk2  = __shfl_xor(rk, m, WAVE);
                const int64_t t2   = __shfl_xor(t, m, WAVE);
                if (top2 > top || (!(top2 < top) && rk2 < rk)) {
                    top = top2, rk = rk2, t = t2;
                }
            }
            if (seq < p.nseq && r == 0) {
                prev[seq] = t;
                if (blockIdx.x == 0) {
                    p.out[seq * p.out_stride + step] = t;
                }
            }
            STAMP(step, 7);
        }
    }
    if (blockIdx.x == 0) {
        __syncthreads();
        if (threadIdx.x < p.nseq) {
            uint32_t c = 0;
#pragma unroll
            for (int s = 0; s < MAX_SEQ; ++s) {
                c = s == static_cast<int>(threadIdx.x) ? call[s] : c;
            }
            p.tok[threadIdx.x]   = prev[threadIdx.x];
            p.calls[threadIdx.x] = static_cast<int>(c);
            if (threadIdx.x == 0) {
                p.offset[0] += 1;
            }
        }
    }
}

void check(const at::Tensor &t, const at::Tensor &ref, at::ScalarType dtype, const char *name) {
    TORCH_CHECK(t.device() == ref.device() && t.scalar_type() == dtype, name, " must be ", dtype, " on ",
                ref.device());
    TORCH_CHECK((t.stride(-1) == 1 || t.numel() == 1) && reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0, name,
                " must have unit inner stride");
}

// logits [nseq, padded] bf16 (this step's rows), embed [vocab, 256], head [width, 256] bf16, anchor / tok [nseq]
// int64, step_logits [nseq, >= padded] f32 rows or none, temps [nseq] f32, offset [1] int64, part [nseq, blocks, 2]
// f32 scratch, out int64 (sequence s's step token at s * out_stride + step), calls [nseq] int32, peers [tp] int64 on
// the host: every rank's exchange buffer
void markov_sample_step(const at::Tensor &logits, const at::Tensor &embed, const at::Tensor &head,
                        const at::Tensor &anchor, const std::optional<at::Tensor> &step_logits,
                        const at::Tensor &temps, const at::Tensor &offset, int64_t key, int64_t vocab_start,
                        int64_t step, at::Tensor &part, at::Tensor &out, int64_t out_stride, at::Tensor &tok,
                        at::Tensor &calls, const at::Tensor &peers, int64_t rank, bool bump_offset,
                        double deadline_s) {
    const int64_t nseq  = logits.size(0);
    const int64_t width = head.size(0);
    TORCH_CHECK(logits.dim() == 2 && nseq >= 1 && nseq <= MAX_SEQ, "logits [1 .. ", MAX_SEQ, " sequences, padded]");
    TORCH_CHECK(head.dim() == 2 && head.size(1) == DIM && head.is_contiguous() && embed.dim() == 2 &&
                    embed.size(1) == DIM && embed.is_contiguous() && width <= logits.size(1),
                "head [width, 256], embed [vocab, 256] contiguous");
    check(logits, logits, at::kBFloat16, "logits");
    check(embed, logits, at::kBFloat16, "embed");
    check(head, logits, at::kBFloat16, "head");
    TORCH_CHECK(anchor.device() == logits.device() && anchor.scalar_type() == at::kLong && anchor.dim() == 1 &&
                    anchor.size(0) >= nseq,
                "anchor [nseq] int64 (any stride)");
    check(temps, logits, at::kFloat, "temps");
    check(offset, logits, at::kLong, "offset");
    check(part, logits, at::kFloat, "part");
    check(out, logits, at::kLong, "out");
    check(tok, logits, at::kLong, "tok");
    check(calls, logits, at::kInt, "calls");
    TORCH_CHECK(peers.device().is_cpu() && peers.scalar_type() == at::kLong && peers.numel() >= 1 &&
                    peers.numel() <= MAX_TP,
                "peers: every rank's exchange buffer (int64, host)");
    Params p{};
    p.logits        = static_cast<const bfloat16 *>(logits.data_ptr());
    p.logits_stride = logits.stride(0);
    p.embed         = static_cast<const bfloat16 *>(embed.data_ptr());
    p.head          = static_cast<const bfloat16 *>(head.data_ptr());
    p.anchor        = anchor.data_ptr<int64_t>();
    p.anchor_stride = anchor.stride(0);
    if (step_logits) {
        check(*step_logits, logits, at::kFloat, "step_logits");
        TORCH_CHECK(step_logits->dim() == 2 && step_logits->size(0) >= nseq && step_logits->size(1) >= logits.size(1),
                    "step_logits [nseq, >= padded]");
        p.step_logits = step_logits->data_ptr<float>();
        p.sl_stride   = step_logits->stride(0);
    }
    p.temps       = temps.data_ptr<float>();
    p.offset      = offset.data_ptr<int64_t>();
    p.key_lo      = static_cast<uint32_t>(static_cast<uint64_t>(key) & 0xFFFFFFFFull);
    p.key_hi      = static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32);
    p.vocab_start = static_cast<int>(vocab_start);
    p.width       = static_cast<int>(width);
    p.padded      = static_cast<int>(logits.size(1));
    p.step        = static_cast<int>(step);
    p.nseq        = static_cast<int>(nseq);
    p.blocks      = static_cast<int>((logits.size(1) + BLOCK_ROWS - 1) / BLOCK_ROWS);
    TORCH_CHECK(part.numel() >= 2 * nseq * p.blocks, "part [nseq, blocks, 2]");
    p.rank           = static_cast<int>(rank);
    p.tp             = static_cast<int>(peers.numel());
    p.bump_offset    = bump_offset ? 1 : 0;
    p.part           = part.data_ptr<float>();
    p.out            = out.data_ptr<int64_t>();
    p.out_stride     = out_stride;
    p.tok            = tok.data_ptr<int64_t>();
    p.calls          = calls.data_ptr<int>();
    p.deadline_ticks = static_cast<uint64_t>(deadline_s * 1e8); // the 100 MHz realtime clock
    for (int r = 0; r < p.tp; ++r) {
        p.recv[r] = reinterpret_cast<void *>(peers.data_ptr<int64_t>()[r]);
    }
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(logits.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(logits.device().index()).stream();
    markov_sample_step_kernel<<<p.blocks, THREADS, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
    markov_sample_finish_kernel<<<p.nseq, FINISH, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

int64_t block_ctas(int64_t padded) { return (padded + BLOCK_ROWS2 - 1) / BLOCK_ROWS2; }

// whether every CTA of a padded-wide block launch is resident at once (the CTAs wait on each other)
bool markov_block_resident(int64_t padded, int64_t device) {
    const int64_t ctas = block_ctas(padded);
    if (ctas > PART_POLLS * THREADS) {
        return false;
    }
    int cus = 0, per_cu = 0;
    C10_HIP_CHECK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, static_cast<int>(device)));
    C10_HIP_CHECK(hipOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_cu, reinterpret_cast<const void *>(markov_sample_block_kernel), THREADS, 0));
    return ctas <= static_cast<int64_t>(cus) * per_cu;
}

// every step of a block in one launch: logits [nseq, gamma, padded] bf16, step_logits [nseq, gamma, >= padded] f32 or
// none, part the rank's uncached part slots (>= MAX_SEQ * ctas * 16 bytes), out int64 (sequence s's step j token at
// s * out_stride + j); the rest as markov_sample_step's. The noise counter advances once.
void markov_sample_block(const at::Tensor &logits, const at::Tensor &embed, const at::Tensor &head,
                         const at::Tensor &anchor, const std::optional<at::Tensor> &step_logits,
                         const at::Tensor &temps, at::Tensor &offset, int64_t key, int64_t vocab_start,
                         at::Tensor &part, at::Tensor &out, int64_t out_stride, at::Tensor &tok, at::Tensor &calls,
                         const at::Tensor &peers, int64_t rank, double deadline_s) {
    const int64_t nseq  = logits.size(0);
    const int64_t width = head.size(0);
    TORCH_CHECK(logits.dim() == 3 && nseq >= 1 && nseq <= MAX_SEQ && logits.stride(2) == 1,
                "logits [1 .. ", MAX_SEQ, " sequences, gamma, padded]");
    TORCH_CHECK(head.dim() == 2 && head.size(1) == DIM && head.is_contiguous() && embed.dim() == 2 &&
                    embed.size(1) == DIM && embed.is_contiguous() && width <= logits.size(2),
                "head [width, 256], embed [vocab, 256] contiguous");
    TORCH_CHECK(logits.scalar_type() == at::kBFloat16 && embed.scalar_type() == at::kBFloat16 &&
                    head.scalar_type() == at::kBFloat16 && embed.device() == logits.device() &&
                    head.device() == logits.device(),
                "logits, embed, head bf16 on one device");
    TORCH_CHECK(anchor.device() == logits.device() && anchor.scalar_type() == at::kLong && anchor.dim() == 1 &&
                    anchor.size(0) >= nseq,
                "anchor [nseq] int64 (any stride)");
    check(temps, logits, at::kFloat, "temps");
    check(offset, logits, at::kLong, "offset");
    check(out, logits, at::kLong, "out");
    check(tok, logits, at::kLong, "tok");
    check(calls, logits, at::kInt, "calls");
    const int64_t tp = peers.numel();
    TORCH_CHECK(peers.device().is_cpu() && peers.scalar_type() == at::kLong && tp >= 1 && tp <= MAX_TP &&
                    (tp & (tp - 1)) == 0,
                "peers: every rank's exchange buffer (int64, host), a power of two of them");
    BlockParams p{};
    p.logits        = static_cast<const bfloat16 *>(logits.data_ptr());
    p.l_seq         = logits.stride(0);
    p.l_step        = logits.stride(1);
    p.embed         = static_cast<const bfloat16 *>(embed.data_ptr());
    p.head          = static_cast<const bfloat16 *>(head.data_ptr());
    p.anchor        = anchor.data_ptr<int64_t>();
    p.anchor_stride = anchor.stride(0);
    if (step_logits) {
        TORCH_CHECK(step_logits->device() == logits.device() && step_logits->scalar_type() == at::kFloat &&
                        step_logits->dim() == 3 && step_logits->size(0) >= nseq &&
                        step_logits->size(1) >= logits.size(1) && step_logits->size(2) >= logits.size(2) &&
                        step_logits->stride(2) == 1,
                    "step_logits [nseq, gamma, >= padded] f32");
        p.step_logits = step_logits->data_ptr<float>();
        p.sl_seq      = step_logits->stride(0);
        p.sl_step     = step_logits->stride(1);
    }
    p.temps       = temps.data_ptr<float>();
    p.offset      = offset.data_ptr<int64_t>();
    p.key_lo      = static_cast<uint32_t>(static_cast<uint64_t>(key) & 0xFFFFFFFFull);
    p.key_hi      = static_cast<uint32_t>(static_cast<uint64_t>(key) >> 32);
    p.vocab_start = static_cast<int>(vocab_start);
    p.width       = static_cast<int>(width);
    p.padded      = static_cast<int>(logits.size(2));
    p.gamma       = static_cast<int>(logits.size(1));
    p.nseq        = static_cast<int>(nseq);
    p.blocks      = static_cast<int>(block_ctas(logits.size(2)));
    TORCH_CHECK(p.blocks <= PART_POLLS * THREADS, "a block of at most ", PART_POLLS * THREADS * BLOCK_ROWS2, " ids");
    TORCH_CHECK(part.device() == logits.device() && part.numel() * part.element_size() >= MAX_SEQ * p.blocks * 16 &&
                    reinterpret_cast<uintptr_t>(part.data_ptr()) % 16 == 0,
                "part: MAX_SEQ x ctas 16-byte slots");
    p.rank           = static_cast<int>(rank);
    p.tp             = static_cast<int>(tp);
    p.part           = static_cast<uint32x4 *>(part.data_ptr());
    p.out            = out.data_ptr<int64_t>();
    p.out_stride     = out_stride;
    p.tok            = tok.data_ptr<int64_t>();
    p.calls          = calls.data_ptr<int>();
    p.deadline_ticks = static_cast<uint64_t>(deadline_s * 1e8);
    for (int r = 0; r < p.tp; ++r) {
        p.recv[r] = reinterpret_cast<void *>(peers.data_ptr<int64_t>()[r]);
    }
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(logits.device());
    const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA(logits.device().index()).stream();
    markov_sample_block_kernel<<<p.blocks, THREADS, 0, stream>>>(p);
    C10_HIP_KERNEL_LAUNCH_CHECK();
}

#ifdef MARKOV_STAMPS
void markov_stamps(at::Tensor &out) {
    C10_HIP_CHECK(hipDeviceSynchronize());
    C10_HIP_CHECK(hipMemcpyFromSymbol(out.data_ptr(), HIP_SYMBOL(g_st), sizeof(g_st), 0, hipMemcpyDeviceToHost));
}
#endif

} // namespace

#ifndef TORCH_LIBRARY_EXPAND
#define TORCH_LIBRARY_EXPAND(NAME, MODULE) TORCH_LIBRARY(NAME, MODULE)
#endif

TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("markov_sample_step(Tensor logits, Tensor embed, Tensor head, Tensor anchor, Tensor? step_logits, "
          "Tensor temps, Tensor offset, int key, int vocab_start, int step, Tensor(a!) part, Tensor(b!) out, "
          "int out_stride, Tensor(c!) tok, Tensor(d!) calls, Tensor peers, int rank, bool bump_offset, "
          "float deadline_s) -> ()");
    m.impl("markov_sample_step", at::kCUDA, &markov_sample_step);
    m.def("markov_sample_block(Tensor logits, Tensor embed, Tensor head, Tensor anchor, Tensor? step_logits, "
          "Tensor temps, Tensor(a!) offset, int key, int vocab_start, Tensor(b!) part, Tensor(c!) out, "
          "int out_stride, Tensor(d!) tok, Tensor(e!) calls, Tensor peers, int rank, float deadline_s) -> ()");
    m.impl("markov_sample_block", at::kCUDA, &markov_sample_block);
    m.def("markov_block_resident(int padded, int device) -> bool", &markov_block_resident);
#ifdef MARKOV_STAMPS
    m.def("markov_stamps(Tensor(a!) out) -> ()", &markov_stamps);
#endif
}

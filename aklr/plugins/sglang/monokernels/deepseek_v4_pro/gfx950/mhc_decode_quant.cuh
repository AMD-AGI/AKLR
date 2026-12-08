/// \file mhc_decode_quant.cuh
/// \brief The decode-size fused mHC post + next pre at DeepSeek-V4's attention-side boundary: AKLR's HIP schema
/// mhc_fused_post_pre_has_norm_weight_hidden_size7168 (the kernels below are its source, unchanged but for the
/// epilogue), whose RMSNorm kernel also writes the normed row quantized as aiter_w8a8_block_fp8_linear's input
/// quant (1x128 fp8, transposed fp32 scale), so wqkv_a's quant kernel goes. kSplits K splits of the projection:
/// 112 (kCols 4 columns a lane), or 56 (kCols 8) at more rows.
// Fused mHC post/pre decode with split-N projection and per-row Gram reduction.
// SPDX-License-Identifier: MIT
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <hip/hip_runtime.h>
#include <cstdint>
#include <type_traits>

#ifndef MHC_DQ_DIV
#define MHC_DQ_DIV(a, b) __fdiv_rn((a), (b))
#endif

namespace sglang {
inline namespace aklr_v4pro {
// The reached OPUS types are native clang vectors; the reached scalar BF16
// conversion is a round-to-nearest cast on ROCm clang >= 20.
namespace opus {
using bf16_t = __bf16;
template<typename T, int N> using vector_t = T __attribute__((ext_vector_type(N)));
template<typename T, typename U>
__device__ __forceinline__ T cast(U value) { return static_cast<T>(value); }
}
namespace mhc_dq {
template <int ctrl>
    __device__ __forceinline__ float mhc_dpp_f(float v)
    {
        return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
            0, __builtin_bit_cast(int, v), ctrl, 0xf, 0xf, true));
    }

    __device__ __forceinline__ float mhc_wave_sum_all(float v)
    {
        v += mhc_dpp_f<0xb1>(v);
        v += mhc_dpp_f<0x4e>(v);
        v += mhc_dpp_f<0x141>(v);
        v += mhc_dpp_f<0x140>(v);
        v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
            0, __builtin_bit_cast(int, v), 0x142, 0xa, 0xf, false));
        v += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
            0, __builtin_bit_cast(int, v), 0x143, 0xc, 0xf, false));
        return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
    }

    template <int N>
    __device__ __forceinline__ void mhc_wave_sum_all_n(float (&v)[N])
    {
        #pragma unroll
        for (int j = 0; j < N; j++) v[j] += mhc_dpp_f<0xb1>(v[j]);
        #pragma unroll
        for (int j = 0; j < N; j++) v[j] += mhc_dpp_f<0x4e>(v[j]);
        #pragma unroll
        for (int j = 0; j < N; j++) v[j] += mhc_dpp_f<0x141>(v[j]);
        #pragma unroll
        for (int j = 0; j < N; j++) v[j] += mhc_dpp_f<0x140>(v[j]);
        #pragma unroll
        for (int j = 0; j < N; j++)
            v[j] += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                0, __builtin_bit_cast(int, v[j]), 0x142, 0xa, 0xf, false));
        #pragma unroll
        for (int j = 0; j < N; j++)
            v[j] += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                0, __builtin_bit_cast(int, v[j]), 0x143, 0xc, 0xf, false));
        #pragma unroll
        for (int j = 0; j < N; j++)
            v[j] = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v[j]), 63));
    }

    __device__ __forceinline__ float mhc_gram_pack2(float a, float b, float inv)
    {
        const int qa = (int)rintf(fminf(fmaxf(a * inv, -32767.0f), 32767.0f));
        const int qb = (int)rintf(fminf(fmaxf(b * inv, -32767.0f), 32767.0f));
        const unsigned u = ((unsigned)qa & 0xffffu) | ((unsigned)qb << 16);
        return __builtin_bit_cast(float, u);
    }
    __device__ __forceinline__ void mhc_gram_unpack2(float f, float sc, float& a, float& b)
    {
        const int u = __builtin_bit_cast(int, f);
        a = (float)((u << 16) >> 16) * sc;
        b = (float)(u >> 16) * sc;
    }

    template <typename DTYPE_I, int NC, int NS>
    __global__ __launch_bounds__(64, 1)
    void mhc_pre_big_fuse_rmsnorm_decode2_kernel(

        const float* gemm_out_mul,
        const float* gemm_out_sqrsum,
        const DTYPE_I* residual,
        const DTYPE_I* norm_weight,
        const float* hc_scale,
        const float* hc_base,
        int m,
        int n_splits_arg,
        float* post_mix,
        float* comb_mix,
        DTYPE_I* out,
        uint8_t* q_out,
        float* q_scale,
        float rms_eps,
        float hc_pre_eps,
        float hc_sinkhorn_eps,
        float norm_eps,
        float hc_post_mult_value,
        int sinkhorn_repeat)
    {
        const int n_splits = NS > 0 ? NS : n_splits_arg;
        static constexpr int hidden_size = 7168;
        static constexpr int hc_mult = 4;
        static constexpr int hc_mult2 = 16;
        static constexpr int warp_size = 64;
        static constexpr int CHUNK = hidden_size / NC;
        static constexpr int VEC = CHUNK / warp_size;
        static constexpr int gemm_out_mul_stride = 32;
        static constexpr int residual_stride = hc_mult * hidden_size;
        static_assert(hidden_size % NC == 0 && CHUNK % warp_size == 0, "bad chunk");
        static_assert(VEC == 16 || VEC == 8 || VEC == 4 || VEC == 2, "bad VEC");
        using vec_t = opus::vector_t<DTYPE_I, VEC>;
        using fp32x4_t = opus::vector_t<float, 4>;
        typedef float f2_t __attribute__((ext_vector_type(2)));

        const int bid = blockIdx.x;

        const int chunk = bid < 2 * m ? NC + (bid >= m) : (bid - 2 * m) % NC;
        const int row = bid < 2 * m ? (bid < m ? bid : bid - m) : (bid - 2 * m) / NC;
        const int lane = threadIdx.x;
        auto sigmoid = [](float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); };
        const float* g_row = gemm_out_mul + (int64_t)row * gemm_out_mul_stride;
        const int sstride = m * gemm_out_mul_stride;

        if (chunk < NC) {

            const int col0 = chunk * CHUNK + lane * VEC;
            const int head_stride = residual_stride / hc_mult;
            const DTYPE_I* r_ptr = residual + (int64_t)row * residual_stride + col0;
            vec_t v_r[hc_mult];
            #pragma unroll
            for (int h = 0; h < hc_mult; h++) {
                v_r[h] = *reinterpret_cast<const vec_t*>(r_ptr + h * head_stride);
            }
            const vec_t v_w = *reinterpret_cast<const vec_t*>(norm_weight + col0);
            const float hc_scale0 = hc_scale[0];
            const float hb0 = hc_base[0], hb1 = hc_base[1], hb2 = hc_base[2], hb3 = hc_base[3];

            float acc[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float gacc[10];
            #pragma unroll
            for (int j = 0; j < 10; j++) gacc[j] = 0.0f;

            bool gram_ok = true;
            auto add_split = [&](fp32x4_t a, fp32x4_t gd, fp32x4_t go, float q, bool valid) {
                gram_ok &= !valid || __builtin_bit_cast(unsigned, q)
                    == __builtin_bit_cast(unsigned, (gd[0] + gd[1]) + (gd[2] + gd[3]));
                const float sc = go[3] * (1.0f / 32767.0f);
                float o[6];
                mhc_gram_unpack2(go[0], sc, o[0], o[1]);
                mhc_gram_unpack2(go[1], sc, o[2], o[3]);
                mhc_gram_unpack2(go[2], sc, o[4], o[5]);
                #pragma unroll
                for (int j = 0; j < 4; j++) acc[j] += valid ? a[j] : 0.0f;
                acc[4] += valid ? q : 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; j++) gacc[j] += valid ? gd[j] : 0.0f;
                #pragma unroll
                for (int j = 0; j < 6; j++) gacc[4 + j] += valid ? o[j] : 0.0f;
            };
            {
                const int s0 = min(lane, n_splits - 1);
                const int s1 = min(lane + warp_size, n_splits - 1);
                const float* p0 = g_row + s0 * sstride;
                const float* p1 = g_row + s1 * sstride;
                const fp32x4_t a0 = *reinterpret_cast<const fp32x4_t*>(p0);
                const fp32x4_t a1 = *reinterpret_cast<const fp32x4_t*>(p1);
                const fp32x4_t gd0 = *reinterpret_cast<const fp32x4_t*>(p0 + 24);
                const fp32x4_t gd1 = *reinterpret_cast<const fp32x4_t*>(p1 + 24);
                const fp32x4_t go0 = *reinterpret_cast<const fp32x4_t*>(p0 + 28);
                const fp32x4_t go1 = *reinterpret_cast<const fp32x4_t*>(p1 + 28);
                const float q0 = gemm_out_sqrsum[s0 * m + row];
                const float q1 = gemm_out_sqrsum[s1 * m + row];
                add_split(a0, gd0, go0, q0, lane < n_splits);
                add_split(a1, gd1, go1, q1, lane + warp_size < n_splits);
            }
            for (int s = lane + 2 * warp_size; s < n_splits; s += warp_size) {
                const float* p = g_row + s * sstride;
                add_split(*reinterpret_cast<const fp32x4_t*>(p),
                          *reinterpret_cast<const fp32x4_t*>(p + 24),
                          *reinterpret_cast<const fp32x4_t*>(p + 28),
                          gemm_out_sqrsum[s * m + row], true);
            }

            gram_ok = __builtin_amdgcn_ballot_w64(!gram_ok) == 0;
            mhc_wave_sum_all_n<5>(acc);
            const float rms = rsqrtf(acc[4] * (1.0f / (hidden_size * hc_mult)) + rms_eps);
            const float p0 = sigmoid(acc[0] * rms * hc_scale0 + hb0) + hc_pre_eps;
            const float p1 = sigmoid(acc[1] * rms * hc_scale0 + hb1) + hc_pre_eps;
            const float p2 = sigmoid(acc[2] * rms * hc_scale0 + hb2) + hc_pre_eps;
            const float p3 = sigmoid(acc[3] * rms * hc_scale0 + hb3) + hc_pre_eps;

            float s_l = p0 * p0 * gacc[0] + p1 * p1 * gacc[1] + p2 * p2 * gacc[2] + p3 * p3 * gacc[3];
            float s_o = p0 * p1 * gacc[4] + p0 * p2 * gacc[5] + p0 * p3 * gacc[6]
                      + p1 * p2 * gacc[7] + p1 * p3 * gacc[8] + p2 * p3 * gacc[9];
            float ysq = mhc_wave_sum_all(s_l + 2.0f * s_o);
            if (!gram_ok) {

                using v8_t = opus::vector_t<DTYPE_I, 8>;
                const DTYPE_I* rr = residual + (int64_t)row * residual_stride;
                float sq = 0.0f;
                for (int c = lane * 8; c < hidden_size; c += warp_size * 8) {
                    v8_t t[hc_mult];
                    #pragma unroll
                    for (int h = 0; h < hc_mult; h++)
                        t[h] = *reinterpret_cast<const v8_t*>(rr + h * head_stride + c);
                    #pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const float yv = (static_cast<float>(t[0][k]) * p0 + static_cast<float>(t[1][k]) * p1)
                                       + (static_cast<float>(t[2][k]) * p2 + static_cast<float>(t[3][k]) * p3);
                        sq += yv * yv;
                    }
                }
                ysq = mhc_wave_sum_all(sq);
            }
            const float rn = rsqrtf(fmaxf(ysq, 0.0f) * (1.0f / hidden_size) + norm_eps);

            const f2_t pp0 = {p0, p0}, pp1 = {p1, p1}, pp2 = {p2, p2}, pp3 = {p3, p3};
            const f2_t rn2 = {rn, rn};
            vec_t v_o;
            #pragma unroll
            for (int k = 0; k < VEC / 2; k++) {
                f2_t r0 = {static_cast<float>(v_r[0][2 * k]), static_cast<float>(v_r[0][2 * k + 1])};
                f2_t r1 = {static_cast<float>(v_r[1][2 * k]), static_cast<float>(v_r[1][2 * k + 1])};
                f2_t r2 = {static_cast<float>(v_r[2][2 * k]), static_cast<float>(v_r[2][2 * k + 1])};
                f2_t r3 = {static_cast<float>(v_r[3][2 * k]), static_cast<float>(v_r[3][2 * k + 1])};
                f2_t a = r0 * pp0 + r1 * pp1;
                f2_t b = r2 * pp2 + r3 * pp3;
                f2_t yv = a + b;
                f2_t y2 = f2_t{static_cast<float>(opus::cast<DTYPE_I>(yv[0])),
                               static_cast<float>(opus::cast<DTYPE_I>(yv[1]))};
                f2_t w2 = {static_cast<float>(v_w[2 * k]), static_cast<float>(v_w[2 * k + 1])};
                f2_t o = y2 * w2 * rn2;
                v_o[2 * k] = opus::cast<DTYPE_I>(o[0]);
                v_o[2 * k + 1] = opus::cast<DTYPE_I>(o[1]);
            }
            *reinterpret_cast<vec_t*>(out + (int64_t)row * hidden_size + col0) = v_o;
            {
                // The bf16 row just stored, quantized as aiter's
                // dynamic_per_group_scaled_quant: 1x128 groups (16 lanes x 8), amax floored at 1e-10, scale = amax /
                // 448, values * (1 / scale) clamped to +-448 and converted by v_cvt_pk_fp8_f32, scale stored
                // transposed ([hidden / 128, m]).
                static_assert(VEC == 8, "a 128-column group is 16 lanes");
                float amax = 1e-10f;
                #pragma unroll
                for (int k = 0; k < VEC; k++) amax = fmaxf(amax, fabsf(static_cast<float>(v_o[k])));
                #pragma unroll
                for (int off = 1; off < 16; off <<= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 64));
                const float row_scale = amax * static_cast<float>(1. / 448.);
                const float inv = MHC_DQ_DIV(1.0f, row_scale);
                uint32_t w[VEC / 4];
                #pragma unroll
                for (int k = 0; k < VEC / 2; k++) {
                    float a = static_cast<float>(v_o[2 * k]) * inv, b = static_cast<float>(v_o[2 * k + 1]) * inv;
                    const float lo = -448.0f, hi = 448.0f;
                    int pk;
                    asm volatile("v_med3_f32 %1, %1, %3, %4\n"
                                 "v_med3_f32 %2, %2, %3, %4\n"
                                 "v_cvt_pk_fp8_f32 %0, %1, %2"
                                 : "=v"(pk), "+v"(a), "+v"(b)
                                 : "v"(lo), "v"(hi));
                    if (k % 2 == 0) w[k / 2] = static_cast<uint32_t>(pk) & 0xffffu;
                    else w[k / 2] |= (static_cast<uint32_t>(pk) & 0xffffu) << 16;
                }
                *reinterpret_cast<opus::vector_t<uint32_t, VEC / 4>*>(q_out + (int64_t)row * hidden_size + col0) =
                    opus::vector_t<uint32_t, VEC / 4>{w[0], w[1]};
                if ((lane & 15) == 0) q_scale[(col0 / 128) * m + row] = row_scale;
            }

            asm volatile("" :: "s"(post_mix), "s"(comb_mix), "s"(hc_sinkhorn_eps), "s"(q_scale),
                         "s"(hc_post_mult_value), "s"(sinkhorn_repeat));
        } else if (chunk == NC + 1) {

            const float hc_scale1 = hc_scale[1];
            const float hb_post = hc_base[hc_mult + (lane & 3)];
            const float* g_post = g_row + hc_mult;
            fp32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
            float accq = 0.0f;
            for (int s0 = 0; s0 < n_splits; s0 += 128) {
                fp32x4_t g[2];
                float q[2];
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    const int s = min(s0 + lane + 64 * k, n_splits - 1);
                    g[k] = *reinterpret_cast<const fp32x4_t*>(g_post + s * sstride);
                    q[k] = gemm_out_sqrsum[s * m + row];
                }
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    const bool ok = s0 + lane + 64 * k < n_splits;
                    acc += ok ? g[k] : fp32x4_t{0.0f, 0.0f, 0.0f, 0.0f};
                    accq += ok ? q[k] : 0.0f;
                }
            }
            float rv[5] = {acc[0], acc[1], acc[2], acc[3], accq};
            mhc_wave_sum_all_n<5>(rv);
            const float rms = rsqrtf(rv[4] * (1.0f / (hidden_size * hc_mult)) + rms_eps);
            const int jj = lane & 3;
            const float val = (jj & 2) ? ((jj & 1) ? rv[3] : rv[2]) : ((jj & 1) ? rv[1] : rv[0]);
            if (lane < hc_mult)
                post_mix[row * hc_mult + jj] = sigmoid(val * rms * hc_scale1 + hb_post) * hc_post_mult_value;
        } else {

            const float hc_scale2 = hc_scale[2];
            const float hb_mix = hc_base[2 * hc_mult + (lane & 15)];
            const int gi = lane >> 4;
            const int sg = lane & 15;
            static constexpr int UNR = 7;
            fp32x4_t acc = {0.0f, 0.0f, 0.0f, 0.0f};
            float accq = 0.0f;
            const float* g_lane = g_row + 2 * hc_mult + gi * 4;
            auto load_pass = [&](int s0, auto check_t) {
                constexpr bool CHECK = decltype(check_t)::value;
                fp32x4_t g[UNR];
                if constexpr (CHECK) {
                    #pragma unroll
                    for (int u = 0; u < UNR; u++) {
                        const int s = min(s0 + sg + u * 16, n_splits - 1);
                        g[u] = *reinterpret_cast<const fp32x4_t*>(g_lane + s * sstride);
                    }
                } else {
                    const float* p = g_lane + (uint32_t)((s0 + sg) * sstride);
                    const uint32_t step = 16u * (uint32_t)sstride;
                    #pragma unroll
                    for (int u = 0; u < UNR; u++)
                        g[u] = *reinterpret_cast<const fp32x4_t*>(p + (size_t)(u * step));
                }
                float q[2];
                #pragma unroll
                for (int k = 0; k < 2; k++) {
                    const int s = min(s0 + lane + 64 * k, n_splits - 1);
                    q[k] = gemm_out_sqrsum[s * m + row];
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int u = 0; u < UNR; u++) {
                    if (CHECK && s0 + sg + u * 16 >= n_splits) g[u] = fp32x4_t{0.0f, 0.0f, 0.0f, 0.0f};
                }
                #pragma unroll
                for (int w = 1; w < UNR; w *= 2) {
                    #pragma unroll
                    for (int u = 0; u + w < UNR; u += 2 * w) g[u] += g[u + w];
                }
                acc += g[0];
                #pragma unroll
                for (int k = 0; k < 2; k++) {

                    const int s = s0 + lane + 64 * k;
                    accq += (lane + 64 * k < 16 * UNR && s < n_splits) ? q[k] : 0.0f;
                }
            };
            for (int s0 = 0; s0 < n_splits; s0 += 16 * UNR) {
                if (s0 + 16 * UNR <= n_splits) load_pass(s0, std::false_type{});
                else                           load_pass(s0, std::true_type{});
            }

            float rv[5] = {acc[0], acc[1], acc[2], acc[3], accq};
            #pragma unroll
            for (int j = 0; j < 5; j++) rv[j] += mhc_dpp_f<0xb1>(rv[j]);
            #pragma unroll
            for (int j = 0; j < 5; j++) rv[j] += mhc_dpp_f<0x4e>(rv[j]);
            #pragma unroll
            for (int j = 0; j < 5; j++) rv[j] += mhc_dpp_f<0x141>(rv[j]);
            #pragma unroll
            for (int j = 0; j < 5; j++) rv[j] += mhc_dpp_f<0x140>(rv[j]);
            float qv = rv[4];
            qv += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                0, __builtin_bit_cast(int, qv), 0x142, 0xa, 0xf, false));
            qv += __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(
                0, __builtin_bit_cast(int, qv), 0x143, 0xc, 0xf, false));
            const float sqrsum = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, qv), 63));

            const float lo = (lane & 1) ? rv[1] : rv[0];
            const float hi = (lane & 1) ? rv[3] : rv[2];
            const float mine = (lane & 2) ? hi : lo;
            const int src = (lane & 12) * 4 + (lane & 3);
            const float val = __builtin_bit_cast(float,
                __builtin_amdgcn_ds_bpermute(src << 2, __builtin_bit_cast(int, mine)));
            const float rms = rsqrtf(sqrsum * (1.0f / (hidden_size * hc_mult)) + rms_eps);
            float c = val * rms * hc_scale2 + hb_mix;
            float row_max = fmaxf(c, mhc_dpp_f<0xb1>(c));
            row_max = fmaxf(row_max, mhc_dpp_f<0x4e>(row_max));
            c = __expf(c - row_max);
            float rsum = c + mhc_dpp_f<0xb1>(c);
            rsum += mhc_dpp_f<0x4e>(rsum);
            c = c * __builtin_amdgcn_rcpf(rsum) + hc_sinkhorn_eps;
            float csum = c + mhc_dpp_f<0x124>(c);
            csum += mhc_dpp_f<0x128>(csum);
            c = c * __builtin_amdgcn_rcpf(csum + hc_sinkhorn_eps);

            const float e4 = 0.25f * hc_sinkhorn_eps;

            const f2_t e4z = {e4, 0.0f};
            float ce = c + e4;
            auto sk_iter = [&]() {
                float rs = ce + mhc_dpp_f<0xb1>(ce);
                rs += mhc_dpp_f<0x4e>(rs);
                const float r1 = __builtin_amdgcn_rcpf(rs);
                f2_t t = f2_t{c, c} * f2_t{r1, r1} + e4z;
                ce = t[0]; c = t[1];
                float cs = ce + mhc_dpp_f<0x124>(ce);
                cs += mhc_dpp_f<0x128>(cs);
                const float r2 = __builtin_amdgcn_rcpf(cs);
                t = f2_t{c, c} * f2_t{r2, r2} + e4z;
                ce = t[0]; c = t[1];
            };
            if (sinkhorn_repeat == 20) {
                #pragma unroll
                for (int i = 0; i < 19; i++) sk_iter();
            } else {
                for (int i = 0; i < sinkhorn_repeat - 1; i++) sk_iter();
            }
            if (lane < hc_mult2) comb_mix[row * hc_mult2 + lane] = c;
        }
    }

__device__ __forceinline__ float mhc_sum_xor16_32(float v)
    {
#if defined(__gfx950__)
        auto a = __builtin_amdgcn_permlane16_swap(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), false, false);
        v = __builtin_bit_cast(float, (int)a[0]) + __builtin_bit_cast(float, (int)a[1]);
        auto b = __builtin_amdgcn_permlane32_swap(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v), false, false);
        v = __builtin_bit_cast(float, (int)b[0]) + __builtin_bit_cast(float, (int)b[1]);
        return v;
#else
        v += __shfl_xor(v, 16, 64);
        v += __shfl_xor(v, 32, 64);
        return v;
#endif
    }

    template <typename DTYPE_I, int KPL>
    __global__ __launch_bounds__(256, 1)
    void mhc_fused_post_pre_small_kernel(

        const DTYPE_I* x,
        const DTYPE_I* residual,
        const float* fn,
        const float* post_layer_mix,
        const float* comb_res_mix,
        int m,
        int hidden_size,
        int x_stride,
        int out_stride,
        float* out,
        float* sqrsum,
        DTYPE_I* next_residual)
    {
        static constexpr int hc_mult = 4;
        static constexpr int hc_mult3 = 24;
        static constexpr int ks = 16 * KPL;
        using act_t = opus::vector_t<DTYPE_I, KPL>;
        using fv_t = opus::vector_t<float, KPL>;
        using fp32x4_t = opus::vector_t<float, 4>;

        const int nb = blockIdx.y;
        const int s = blockIdx.z;
        const int warp = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
        const int lane = threadIdx.x % 64;
        const int r16 = lane % 16;
        const int g = lane / 16;
        const int row = blockIdx.x * 16 + r16;
        const bool row_ok = row < m;
        const int rowc = row_ok ? row : m - 1;
        const int hc_hidden = hc_mult * hidden_size;
        const int k0 = s * ks + warp * (4 * KPL) + g * KPL;

        const fp32x4_t v_post = *reinterpret_cast<const fp32x4_t*>(post_layer_mix + rowc * hc_mult);
        fp32x4_t v_comb[hc_mult];
        #pragma unroll
        for (int h = 0; h < hc_mult; h++)
            v_comb[h] = *reinterpret_cast<const fp32x4_t*>(comb_res_mix + rowc * 16 + h * hc_mult);
        const act_t v_x = *reinterpret_cast<const act_t*>(x + (int64_t)rowc * x_stride + k0);
        const DTYPE_I* r_ptr = residual + (int64_t)rowc * hc_hidden + k0;
        act_t v_r[hc_mult];
        #pragma unroll
        for (int h = 0; h < hc_mult; h++) v_r[h] = *reinterpret_cast<const act_t*>(r_ptr + h * hidden_size);
        const int n = nb * 16 + r16;
        const int nc = n < hc_mult3 ? n : hc_mult3 - 1;
        const float* f_ptr = fn + (int64_t)nc * hc_hidden + k0;
        fv_t v_f[hc_mult];
        #pragma unroll
        for (int h = 0; h < hc_mult; h++) v_f[h] = *reinterpret_cast<const fv_t*>(f_ptr + h * hidden_size);

        __builtin_amdgcn_sched_barrier(0);

        float res[hc_mult][KPL];
        #pragma unroll
        for (int w = 0; w < hc_mult; w++) {
            #pragma unroll
            for (int k = 0; k < KPL; k++) {
                float v = static_cast<float>(v_x[k]) * v_post[w];
                #pragma unroll
                for (int h = 0; h < hc_mult; h++) v += static_cast<float>(v_r[h][k]) * v_comb[h][w];
                res[w][k] = v;
            }
        }

        auto store_nres = [&]() {
            if (nb == 0 && row_ok) {
                #pragma unroll
                for (int w = 0; w < hc_mult; w++) {
                    act_t o;
                    #pragma unroll
                    for (int k = 0; k < KPL; k++) o[k] = opus::cast<DTYPE_I>(res[w][k]);
                    *reinterpret_cast<act_t*>(next_residual + (int64_t)row * hc_hidden + w * hidden_size + k0) = o;
                }
            }
        };

        fp32x4_t acc[hc_mult];
        auto gemm = [&]() {
            #pragma unroll
            for (int w = 0; w < hc_mult; w++) {
                acc[w] = fp32x4_t{0.0f, 0.0f, 0.0f, 0.0f};
                #pragma unroll
                for (int k = 0; k < KPL; k++)
                    acc[w] = __builtin_amdgcn_mfma_f32_16x16x4f32(v_f[w][k], res[w][k], acc[w], 0, 0, 0);
            }
        };
        store_nres();
        __builtin_amdgcn_sched_barrier(0);
        gemm();

        __shared__ float s_acc[3][64][4];
        __shared__ float s_aux[4][16][8];
        float aux[6];
        if (nb == 0) {
            #pragma unroll
            for (int w = 0; w < hc_mult; w++) {
                float d = 0.0f;
                #pragma unroll
                for (int k = 0; k < KPL; k++) d += res[w][k] * res[w][k];
                aux[w] = d;
            }
            #pragma unroll
            for (int j = 0; j < 4; j++) aux[j] = mhc_sum_xor16_32(aux[j]);
        } else {
            #pragma unroll
            for (int j = 0; j < 6; j++) aux[j] = 0.0f;
            #pragma unroll
            for (int k = 0; k < KPL; k++) {
                aux[0] += res[0][k] * res[1][k]; aux[1] += res[0][k] * res[2][k];
                aux[2] += res[0][k] * res[3][k]; aux[3] += res[1][k] * res[2][k];
                aux[4] += res[1][k] * res[3][k]; aux[5] += res[2][k] * res[3][k];
            }
            #pragma unroll
            for (int j = 0; j < 6; j++) aux[j] = mhc_sum_xor16_32(aux[j]);
        }
        fp32x4_t c = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        if (warp != 0) *reinterpret_cast<fp32x4_t*>(&s_acc[warp - 1][lane][0]) = c;
        if (g == 0) {
            if (nb == 0) {
                *reinterpret_cast<fp32x4_t*>(&s_aux[warp][r16][0]) = fp32x4_t{aux[0], aux[1], aux[2], aux[3]};
            } else {
                *reinterpret_cast<fp32x4_t*>(&s_aux[warp][r16][0]) = fp32x4_t{aux[0], aux[1], aux[2], aux[3]};
                s_aux[warp][r16][4] = aux[4];
                s_aux[warp][r16][5] = aux[5];
            }
        }
        __syncthreads();
        if (warp == 0) {
            #pragma unroll
            for (int w = 0; w < 3; w++) c += *reinterpret_cast<const fp32x4_t*>(&s_acc[w][lane][0]);
            float* o_ptr = out + ((int64_t)s * m + row) * out_stride + nb * 16 + g * 4;
            if (nb == 0) {
                if (row_ok) {
                    *reinterpret_cast<fp32x4_t*>(o_ptr) = c;
                    if (g == 0) {
                        fp32x4_t d = *reinterpret_cast<const fp32x4_t*>(&s_aux[0][r16][0]);
                        #pragma unroll
                        for (int w = 1; w < 4; w++) d += *reinterpret_cast<const fp32x4_t*>(&s_aux[w][r16][0]);
                        *reinterpret_cast<fp32x4_t*>(o_ptr + 24) = d;
                        sqrsum[s * m + row] = (d[0] + d[1]) + (d[2] + d[3]);
                    }
                }
            } else if (row_ok) {
                if (g < 2) {
                    *reinterpret_cast<fp32x4_t*>(o_ptr) = c;
                } else if (g == 3) {
                    float G[6];
                    #pragma unroll
                    for (int j = 0; j < 6; j++)
                        G[j] = (s_aux[0][r16][j] + s_aux[1][r16][j]) + (s_aux[2][r16][j] + s_aux[3][r16][j]);
                    float M = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 6; j++) M = fmaxf(M, fabsf(G[j]));
                    const float inv = M > 0.0f ? 32767.0f / M : 0.0f;
                    *reinterpret_cast<fp32x4_t*>(o_ptr) = fp32x4_t{
                        mhc_gram_pack2(G[0], G[1], inv), mhc_gram_pack2(G[2], G[3], inv),
                        mhc_gram_pack2(G[4], G[5], inv), M};
                }
            }
        }
    }
}  // namespace mhc_dq

template <int kSplits, int kCols>
struct MhcDecodeQuantKernel {
  static constexpr int kHidden = 7168;
  static void run(
      const tvm::ffi::TensorView x,            // [m, 7168] bf16
      const tvm::ffi::TensorView residual,     // [m, 4, 7168] bf16
      const tvm::ffi::TensorView post_mix,     // [m, 4] fp32
      const tvm::ffi::TensorView comb_mix,     // [m, 4, 4] fp32
      const tvm::ffi::TensorView proj_weight,  // [24, 4 * 7168] fp32
      const tvm::ffi::TensorView mix_scale,    // [3] fp32
      const tvm::ffi::TensorView mix_bias,     // [24] fp32
      const tvm::ffi::TensorView norm_weight,  // [7168] bf16
      const tvm::ffi::TensorView partials,     // [kSplits, m, 32] fp32 scratch
      const tvm::ffi::TensorView squares,      // [kSplits, m] fp32 scratch
      const tvm::ffi::TensorView next_post_mix,
      const tvm::ffi::TensorView next_comb_mix,
      const tvm::ffi::TensorView layer_input,  // [m, 7168] bf16
      const tvm::ffi::TensorView next_residual,
      const tvm::ffi::TensorView q_out,        // [m, 7168] fp8 (as uint8)
      const tvm::ffi::TensorView q_scale,      // [56, m] fp32
      double rms_eps,
      double pre_eps,
      double sinkhorn_eps,
      double post_multiplier,
      int64_t sinkhorn_iters,
      double norm_eps) {
    using namespace host;
    auto M = SymbolicSize{"m"};
    auto device_ = SymbolicDevice{};
    device_.set_options<kDLGPU>();
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(x);
    TensorMatcher({M, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(layer_input);
    TensorMatcher({M, 4, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(residual);
    TensorMatcher({M, 4, kHidden}).with_dtype<bf16_t>().with_device(device_).verify(next_residual);
    TensorMatcher({M, 4}).with_dtype<float>().with_device(device_).verify(post_mix);
    TensorMatcher({M, 4}).with_dtype<float>().with_device(device_).verify(next_post_mix);
    TensorMatcher({M, 4, 4}).with_dtype<float>().with_device(device_).verify(comb_mix);
    TensorMatcher({M, 4, 4}).with_dtype<float>().with_device(device_).verify(next_comb_mix);
    TensorMatcher({24, 4 * kHidden}).with_dtype<float>().with_device(device_).verify(proj_weight);
    TensorMatcher({3}).with_dtype<float>().with_device(device_).verify(mix_scale);
    TensorMatcher({24}).with_dtype<float>().with_device(device_).verify(mix_bias);
    TensorMatcher({kHidden}).with_dtype<bf16_t>().with_device(device_).verify(norm_weight);
    TensorMatcher({kSplits, M, 32}).with_dtype<float>().with_device(device_).verify(partials);
    TensorMatcher({kSplits, M}).with_dtype<float>().with_device(device_).verify(squares);
    TensorMatcher({M, kHidden}).with_dtype<uint8_t>().with_device(device_).verify(q_out);
    TensorMatcher({kHidden / 128, M}).with_dtype<float>().with_device(device_).verify(q_scale);
    const int rows = static_cast<int>(M.unwrap());
    if (rows == 0) return;
    const auto dev = device_.unwrap();
    LaunchKernel(dim3((rows + 15) / 16, 2, kSplits), dim3(256), dev)(
        mhc_dq::mhc_fused_post_pre_small_kernel<opus::bf16_t, kCols>,
        static_cast<const opus::bf16_t*>(x.data_ptr()),
        static_cast<const opus::bf16_t*>(residual.data_ptr()),
        static_cast<const float*>(proj_weight.data_ptr()),
        static_cast<const float*>(post_mix.data_ptr()),
        static_cast<const float*>(comb_mix.data_ptr()), rows, kHidden, kHidden, 32,
        static_cast<float*>(partials.data_ptr()), static_cast<float*>(squares.data_ptr()),
        static_cast<opus::bf16_t*>(next_residual.data_ptr()));
    LaunchKernel(dim3(16 * rows), dim3(64), dev)(
        mhc_dq::mhc_pre_big_fuse_rmsnorm_decode2_kernel<opus::bf16_t, 14, kSplits>,
        static_cast<const float*>(partials.data_ptr()),
        static_cast<const float*>(squares.data_ptr()),
        static_cast<const opus::bf16_t*>(next_residual.data_ptr()),
        static_cast<const opus::bf16_t*>(norm_weight.data_ptr()),
        static_cast<const float*>(mix_scale.data_ptr()),
        static_cast<const float*>(mix_bias.data_ptr()), rows, kSplits,
        static_cast<float*>(next_post_mix.data_ptr()),
        static_cast<float*>(next_comb_mix.data_ptr()),
        static_cast<opus::bf16_t*>(layer_input.data_ptr()),
        static_cast<uint8_t*>(q_out.data_ptr()),
        static_cast<float*>(q_scale.data_ptr()),
        static_cast<float>(rms_eps), static_cast<float>(pre_eps), static_cast<float>(sinkhorn_eps),
        static_cast<float>(norm_eps), static_cast<float>(post_multiplier), static_cast<int>(sinkhorn_iters));
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

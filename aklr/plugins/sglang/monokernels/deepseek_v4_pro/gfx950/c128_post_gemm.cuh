/**
 * \brief A C128 layer's post-GEMM kernels of a target verify as one launch.
 *
 * Independent roles (each reads only GEMM outputs and its own caches), no hand-off between blocks:
 *  - compressor: compress + state write + norm/rope/fp8 two-pool store, fused_flash_c128_prefill_write_store
 *    <512, float, float, float, false, bf16>'s body (the fused compress + write + store), from c128_v2.cuh itself,
 *  - Q and KV norm + RoPE (+ SWA ring store): aiter's fuse_qk_norm_rope_finegrained_impl Q and K waves (bf16 -> fp8
 *    Q with inline e8m0 x2, group 64, no q weight, GPT-J; K to the fp8 SWA ring + bf16 rope pool), ported
 *    to HIP (the same code as c4_post_gemm.cuh's), one wave a (row, head) and one a row.
 * Every role is the original's code on the same operands: outputs are bit-identical. Blocks are 512 threads (the
 * C128 roles' size: 16 logical 32-lane warps); the wave roles take eight waves a block.
 */
#include "compress_c128.cuh"

namespace sglang {
inline namespace aklr_v4pro {
namespace c128_post {

struct QKParams {
  const uint16_t* q;         // [R, 16, 512] bf16 (wq_b out), row stride q_stride
  int64_t q_stride;
  const uint16_t* kv;        // [R, 512] bf16, row stride kv_stride
  int64_t kv_stride;
  const uint16_t* k_weight;  // [512] bf16
  const uint16_t* cos_c;     // [max_pos, 32] bf16
  const uint16_t* sin_c;
  int32_t max_pos;
  const int64_t* positions;  // [R]
  uint8_t* q_out;            // [R, 16, 512] fp8 nope + inline scales
  uint16_t* q_rope;          // [R, 16, 64] bf16
  uint8_t* swa_nope;         // [rows, 512]
  uint16_t* swa_rope;        // [rows, 64] bf16
  const int32_t* swa_loc;    // [R]
  int64_t swa_rows;
  float eps;
  int32_t R;
};


typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned u32x2 __attribute__((ext_vector_type(2)));

constexpr int kHD = 512, kNope = 448, kNH = 16;

SGL_DEVICE uint16_t f2bf(float f) {  // RNE (finite inputs), as __float2bfloat16
  uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
SGL_DEVICE float bf2f(uint32_t h) { return __uint_as_float(h << 16); }
// aiter fp_f32_to_e8m0_block_scale<RoundUp, FP8_E4M3>: ceil_pow2(amax / 448)
SGL_DEVICE float e8m0_dq(float amax, uint32_t& byte) {
  const uint32_t u32 = __float_as_uint(amax * (1.0f / 448.0f));
  uint32_t e = ((u32 & 0x7FFFFFFFu) + 0x7FFFFFu) >> 23;
  e = e < 0xFFu ? e : 0xFFu;
  const float dq = __uint_as_float(e << 23);
  byte = (__float_as_uint(dq) >> 23) & 0xFFu;
  return dq;
}
template <bool HI>
SGL_DEVICE unsigned pk_fp8(float a, float b, unsigned w) {
  return (unsigned)__builtin_amdgcn_cvt_pk_fp8_f32(a, b, (int)w, HI);
}
SGL_DEVICE void bf8(u32x4 v, float (&f)[8]) {
  for (int i = 0; i < 4; ++i) f[2 * i] = bf2f(v[i] & 0xffffu), f[2 * i + 1] = bf2f(v[i] >> 16);
}

// aiter's Q wave (fuse_qk_norm_rope_finegrained_impl, q_dt fp8, Q_GROUP_SIZE 64, no q weight, GPT-J)
SGL_DEVICE void q_wave(const QKParams& a, int m, int h, int tid) {
  constexpr int VEC = 8, PE0 = kNope / VEC, QRED = 64 / VEC;
  const u32x4 raw = *reinterpret_cast<const u32x4*>(a.q + m * a.q_stride + h * kHD + tid * VEC);
  float v[VEC];
  bf8(raw, v);
  float sum_sq = 0.0f, amax_raw = 0.0f;
  const bool nope = tid < PE0;
#pragma unroll
  for (int i = 0; i < VEC; i++) {
    const float val = v[i];
    sum_sq += val * val;
    if (nope) amax_raw = fmaxf(amax_raw, fabsf(val * 1.0f));
  }
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    sum_sq += __shfl_xor(sum_sq, off, 64);
    if (off < QRED) amax_raw = fmaxf(amax_raw, __shfl_xor(amax_raw, off, 64));
  }
  const float rs = rsqrtf(sum_sq / static_cast<float>(kHD) + a.eps);
  const float amax_norm = amax_raw * rs;
  uint32_t byte;
  const float dq = e8m0_dq(fmaxf(amax_norm, 1e-10f), byte);
  const float factor = rs * __builtin_amdgcn_rcpf(dq);
  uint8_t* qo = a.q_out + ((size_t)m * kNH + h) * kHD;
  if (nope) {
    *reinterpret_cast<uint16_t*>(qo + kNope + (tid / QRED) * 2) = (uint16_t)(byte | (byte << 8));
    float f[VEC];
    for (int i = 0; i < VEC; i++) f[i] = v[i] * 1.0f * factor;
    unsigned w0 = 0, w1 = 0;
    w0 = pk_fp8<false>(f[0], f[1], w0);
    w0 = pk_fp8<true>(f[2], f[3], w0);
    w1 = pk_fp8<false>(f[4], f[5], w1);
    w1 = pk_fp8<true>(f[6], f[7], w1);
    *reinterpret_cast<u32x2*>(qo + tid * VEC) = u32x2{w0, w1};
  } else {
    int pos = (int)a.positions[m];
    pos = pos < 0 ? 0 : (pos >= a.max_pos ? a.max_pos - 1 : pos);
    const int pl = tid - PE0;
    const uint16_t* cp = a.cos_c + pos * 32 + pl * 4;
    const uint16_t* sp = a.sin_c + pos * 32 + pl * 4;
    const u32x2 cv = *reinterpret_cast<const u32x2*>(cp), sv = *reinterpret_cast<const u32x2*>(sp);
    float c[4] = {bf2f(cv[0] & 0xffff), bf2f(cv[0] >> 16), bf2f(cv[1] & 0xffff), bf2f(cv[1] >> 16)};
    float s[4] = {bf2f(sv[0] & 0xffff), bf2f(sv[0] >> 16), bf2f(sv[1] & 0xffff), bf2f(sv[1] >> 16)};
    float normed[VEC], out[VEC];
    for (int i = 0; i < VEC; i++) normed[i] = v[i] * rs * 1.0f;
    for (int i = 0; i < VEC; i += 2) {
      const float fqx = normed[i], fqy = normed[i + 1];
      out[i] = fqx * c[i >> 1] - fqy * s[i >> 1];
      out[i + 1] = fqy * c[i >> 1] + fqx * s[i >> 1];
    }
    u32x4 r;
    for (int i = 0; i < 4; i++) r[i] = (unsigned)f2bf(out[2 * i]) | ((unsigned)f2bf(out[2 * i + 1]) << 16);
    *reinterpret_cast<u32x4*>(a.q_rope + ((size_t)m * kNH + h) * 64 + pl * VEC) = r;
  }
}

// aiter's K wave (fp8 nope + inline e8m0 x2, RoPE'd bf16 pe), written to the SWA ring row only
SGL_DEVICE void k_wave(const QKParams& a, int m, int tid) {
  constexpr int VEC = 8, PE0 = kNope / VEC, RED = 64 / VEC;
  const int64_t pos = a.positions[m];
  int64_t row = a.swa_loc[m];
  if (pos < 0 || row < 0 || row >= a.swa_rows) return;
  const u32x4 raw = *reinterpret_cast<const u32x4*>(a.kv + (size_t)m * a.kv_stride + tid * VEC);
  const u32x4 rw = *reinterpret_cast<const u32x4*>(a.k_weight + tid * VEC);
  float v[VEC], w[VEC];
  bf8(raw, v);
  bf8(rw, w);
  const bool nope = tid < PE0;
  float sum_sq = 0.0f, amax_raw = 0.0f;
#pragma unroll
  for (int i = 0; i < VEC; ++i) {
    const float val = v[i];
    sum_sq += val * val;
    if (nope) amax_raw = fmaxf(amax_raw, fabsf(val * w[i]));
  }
#pragma unroll
  for (int off = 32; off > 0; off >>= 1) {
    sum_sq += __shfl_xor(sum_sq, off, 64);
    if (off < RED) amax_raw = fmaxf(amax_raw, __shfl_xor(amax_raw, off, 64));
  }
  const float rs = rsqrtf(sum_sq / static_cast<float>(kHD) + a.eps);
  const float amax_norm = amax_raw * rs;
  uint32_t byte;
  const float dq = e8m0_dq(fmaxf(amax_norm, 1e-10f), byte);
  uint8_t* so = a.swa_nope + row * kHD;
  if (nope) {
    *reinterpret_cast<uint16_t*>(so + kNope + (tid / RED) * 2) = (uint16_t)(byte | (byte << 8));
    const float factor = rs * __builtin_amdgcn_rcpf(dq);
    uint8_t o8[VEC];
    for (int i = 0; i < VEC; i++) o8[i] = (uint8_t)(pk_fp8<false>(v[i] * w[i] * factor, 0.0f, 0u) & 0xff);
    u32x2 o;
    o[0] = o8[0] | (o8[1] << 8) | (o8[2] << 16) | ((unsigned)o8[3] << 24);
    o[1] = o8[4] | (o8[5] << 8) | (o8[6] << 16) | ((unsigned)o8[7] << 24);
    *reinterpret_cast<u32x2*>(so + tid * VEC) = o;
  } else {
    int p = (int)pos;
    p = p >= a.max_pos ? a.max_pos - 1 : p;
    const int pl = tid - PE0;
    const u32x2 cv = *reinterpret_cast<const u32x2*>(a.cos_c + p * 32 + pl * 4);
    const u32x2 sv = *reinterpret_cast<const u32x2*>(a.sin_c + p * 32 + pl * 4);
    float c[4] = {bf2f(cv[0] & 0xffff), bf2f(cv[0] >> 16), bf2f(cv[1] & 0xffff), bf2f(cv[1] >> 16)};
    float s[4] = {bf2f(sv[0] & 0xffff), bf2f(sv[0] >> 16), bf2f(sv[1] & 0xffff), bf2f(sv[1] >> 16)};
    float kn[VEC];
    for (int i = 0; i < VEC; i++) kn[i] = v[i] * rs * w[i];
    uint16_t* ro = a.swa_rope + row * 64 + pl * VEC;
    for (int i = 0; i < VEC; i += 2) {
      const float fkx = kn[i], fky = kn[i + 1], fc = c[i >> 1], fs = s[i >> 1];
      ro[i] = f2bf(__builtin_fmaf(fkx, fc, -(fky * fs)));
      ro[i + 1] = f2bf(__builtin_fmaf(fky, fc, fkx * fs));
    }
  }
}

// aiter's rope_hadamard_rotate_activation_fp4quant_kernel<bf16, fp4, true, 128, 16>: a wave takes rows
// [8w, 8w + 8), 8 lanes a row, 16 values a lane; the Hadamard / fp4 steps are c4_idx_store_epilogue's (the same
// aiter code on the K side) without the RMSNorm.

struct Blocks {
  uint32_t c, w, qk;  // compress blocks, write blocks, Q/K wave blocks, in this order
};

C128_KERNEL void c128_post_gemm_kernel(const __grid_constant__ Compress128PrefillParams cp,
                                       const __grid_constant__ C128StoreParams cs, const __grid_constant__ QKParams qk,
                                       const Blocks nb) {
  uint32_t b = blockIdx.x;
  if (b < nb.c) {  // compressor first: its state reads are the longest chain
    flash_c128_prefill_role<512, float, float, float, false, bf16_t>(cp, b);
    c128_store_epilogue<C128Trait<512>::kNumSplit>(cp, cs, b / C128Trait<512>::kNumSplit);
    return;
  }
  b -= nb.c;
  if (b < nb.w) {
    write_c128_prefill_role<512, float, float, float, false, bf16_t>(cp, b);
    return;
  }
  b -= nb.w;
  const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
  const int w = b * 8 + wave;  // (row, head 0..15) Q waves, head 16 = the row's K wave
  const int m = w / (kNH + 1), h = w % (kNH + 1);
  if (m >= qk.R) return;
  if (h < kNH) q_wave(qk, m, h, lane);
  else if (qk.swa_nope != nullptr) k_wave(qk, m, lane);
}

}  // namespace c128_post

struct C128PostGemm {
  static void run(
      const tvm::ffi::TensorView q, const tvm::ffi::TensorView kv, const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_c, const tvm::ffi::TensorView sin_c, const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView q_out, const tvm::ffi::TensorView q_rope, const tvm::ffi::TensorView swa_nope,
      const tvm::ffi::TensorView swa_rope, const tvm::ffi::TensorView swa_loc, const double qk_eps,
      const tvm::ffi::TensorView c_buf, const tvm::ffi::TensorView c_in, const tvm::ffi::TensorView c_out,
      const tvm::ffi::TensorView c_ape, const tvm::ffi::TensorView c_plan_c, const tvm::ffi::TensorView c_plan_w,
      const tvm::ffi::TensorView c_weight, const double c_eps, const tvm::ffi::TensorView c_freqs,
      const tvm::ffi::TensorView c_out_loc, const tvm::ffi::TensorView c_kv, const tvm::ffi::TensorView c_kv_rope,
      const tvm::ffi::TensorView c_counters) {
    using namespace host;
    using namespace c128_post;
    using Trait = C128Trait<512>;
    const auto device = q.device();
    const int32_t R = static_cast<int32_t>(positions.size(0));
    RuntimeCheck(q.size(0) == R && q.stride(q.dim() - 1) == 1, "q [R, 8192] rows");
    RuntimeCheck(kv.size(0) == R && kv.stride(1) == 1, "kv [R, 512] rows");
    RuntimeCheck(cos_c.stride(0) == 32 && sin_c.stride(0) == 32, "cos/sin [max_pos, 32] contiguous");
    RuntimeCheck(c_in.size(1) == 1024 && c_in.stride(0) == 1024 && c_in.stride(1) == 1, "kv_score [N, 1024] contiguous");
    RuntimeCheck(c_kv.stride(0) == 512 && c_kv_rope.stride(0) == 128 && c_kv.size(0) == c_kv_rope.size(0), "pools");
    const QKParams qkp{
        .q = static_cast<const uint16_t*>(q.data_ptr()),
        .q_stride = q.stride(0),
        .kv = static_cast<const uint16_t*>(kv.data_ptr()),
        .kv_stride = kv.stride(0),
        .k_weight = static_cast<const uint16_t*>(k_weight.data_ptr()),
        .cos_c = static_cast<const uint16_t*>(cos_c.data_ptr()),
        .sin_c = static_cast<const uint16_t*>(sin_c.data_ptr()),
        .max_pos = static_cast<int32_t>(cos_c.size(0)),
        .positions = static_cast<const int64_t*>(positions.data_ptr()),
        .q_out = static_cast<uint8_t*>(q_out.data_ptr()),
        .q_rope = static_cast<uint16_t*>(q_rope.data_ptr()),
        .swa_nope = static_cast<uint8_t*>(swa_nope.data_ptr()),
        .swa_rope = static_cast<uint16_t*>(swa_rope.data_ptr()),
        .swa_loc = static_cast<const int32_t*>(swa_loc.data_ptr()),
        .swa_rows = swa_nope.size(0),
        .eps = static_cast<float>(qk_eps),
        .R = R,
    };
    const auto num_c = static_cast<uint32_t>(c_plan_c.size(0)), num_w = static_cast<uint32_t>(c_plan_w.size(0));
    RuntimeCheck(c_counters.size(0) >= static_cast<int64_t>(num_c), "a counter a compress plan");
    RuntimeCheck(c_out.size(0) >= static_cast<int64_t>(num_c) && c_out.size(1) == 512, "compress out [C, 512]");
    const Compress128PrefillParams cpp{
        .kv_buffer = c_buf.data_ptr(),
        .kv_input = c_in.data_ptr(),
        .kv_output = c_out.data_ptr(),
        .score_bias = c_ape.data_ptr(),
        .plan_c = static_cast<const PlanC*>(c_plan_c.data_ptr()),
        .plan_w = static_cast<const PlanW*>(c_plan_w.data_ptr()),
        .num_compress = num_c,
        .num_write = num_w,
    };
    const C128StoreParams csp{
        .weight = static_cast<const float*>(c_weight.data_ptr()),
        .freqs_cis = static_cast<const float*>(c_freqs.data_ptr()),
        .out_loc = static_cast<const int64_t*>(c_out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(c_kv.data_ptr()),
        .kvcache_rope = static_cast<uint8_t*>(c_kv_rope.data_ptr()),
        .counters = static_cast<uint32_t*>(c_counters.data_ptr()),
        .eps = static_cast<float>(c_eps),
        .compress_ratio = 128,
    };
    const Blocks nb{
        .c = num_c * Trait::kNumSplit,
        .w = div_ceil(num_w * Trait::kNumSplit, Trait::kNumWarps),
        .qk = div_ceil(static_cast<uint32_t>(R) * (kNH + 1), 8u),
    };
    LaunchKernel(nb.c + nb.w + nb.qk, Trait::kBlockSize, device)(c128_post_gemm_kernel, cpp, csp, qkp, nb);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

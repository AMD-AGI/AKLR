/**
 * \brief A C4 layer's four post-GEMM kernels of a target verify as one launch.
 *
 * The four are independent (each reads only GEMM outputs and its own caches), so the launch is a grid of
 * disjoint roles with no hand-off between blocks:
 *  - main compressor: compress + state write + norm/rope/fp8 two-pool store (fused_flash_c4_prefill_write_store
 *    <512, float, float, float, false, bf16>'s body, the fused compress + write + store),
 *  - indexer compressor: compress + state write + fp4 index-K store (fused_flash_c4_prefill_write_idxstore
 *    <128, float, float, bf16, false, bf16>'s body, the fused compress + write + index-K store),
 *  - Q and KV norm + RoPE (+ SWA ring store): aiter's fuse_qk_norm_rope_finegrained_impl Q and K waves
 *    (bf16 -> fp8 Q with inline e8m0 x2, group 64, no q weight, GPT-J; K to the fp8 SWA ring + bf16 rope pool),
 *    ported to HIP, one wave a (row, head) and one a row,
 *  - indexer Q: aiter's rope_hadamard_rotate_activation_fp4quant_kernel<bf16, fp4, true, 128, 16> (RoPE on dims
 *    64..127, 128-point Hadamard, fp4 e2m1 + e8m0 per 32, FlyDSL-preshuffled scales), one wave 8 rows.
 * Every role is the original's code on the same operands: outputs are bit-identical.
 * Blocks are 128 threads (the compress roles' size); the wave roles take two waves a block.
 */
#include "compress_c4.cuh"

namespace sglang {
inline namespace aklr_v4pro {
namespace c4_post {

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

struct IQParams {
  const bf16_t* q;           // [R * 64, 128] bf16 rows
  const bf16_t* cos;         // [rope_len, 32] bf16
  const bf16_t* sin;
  const int64_t* positions;  // [R]
  uint8_t* out;              // [R * 64, 64] packed fp4
  uint8_t* scale;            // [R, 1, 4, 16, 4] e8m0 (FlyDSL preshuffle, 4 m-tiles)
  int32_t m;                 // rows = R * 64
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
SGL_DEVICE void iq_wave(const IQParams& a, int w, int lane) {
#pragma clang fp reassociate(off)
  using namespace c4_idx_store;
  constexpr int kDim = 128, kVec = 16, kRopeHalf = 32, kRopeStart = kDim - 2 * kRopeHalf;
  constexpr float kDimRsqrt = 0.08838834764831845f;
  const int row = w * 8 + lane / 8;
  const int safe_row = row < a.m ? row : a.m - 1;
  const int token = safe_row >> 6;
  const int col_offset = (lane % 8) * kVec;
  const bf16_t* in = a.q + static_cast<int64_t>(safe_row) * kDim + col_offset;
  float af[kVec];
#pragma unroll
  for (int i = 0; i < kVec; i++) af[i] = static_cast<float>(in[i]);
  if (col_offset >= kRopeStart) {
    const int64_t position = a.positions[token];
    const bf16_t* cos_ptr = a.cos + position * kRopeHalf;
    const bf16_t* sin_ptr = a.sin + position * kRopeHalf;
    const int freq_offset = (col_offset - kRopeStart) / 2;
#pragma unroll
    for (int i = 0; i < kVec / 2; i++) {
      const float x = af[2 * i];
      const float y = af[2 * i + 1];
      const float c = static_cast<float>(cos_ptr[freq_offset + i]);
      const float sn = static_cast<float>(sin_ptr[freq_offset + i]);
      af[2 * i] = x * c - y * sn;
      af[2 * i + 1] = y * c + x * sn;
    }
  }
#pragma unroll
  for (int h = 1; h < kVec; h <<= 1) {
#pragma unroll
    for (int j = 0; j < kVec / 2; j++) {
      const int i0 = (j / h) * (2 * h) + j % h;
      const int i1 = i0 + h;
      const float x0 = af[i0];
      const float x1 = af[i1];
      af[i0] = x0 + x1;
      af[i1] = x0 - x1;
    }
  }
#define C4_IQ_INTER(G)                                    \
  _Pragma("unroll") for (int j = 0; j < kVec; j++) {      \
    const float x = swap_thread_data<G>(af[j]);           \
    if (lane % G < G / 2) {                               \
      af[j] = af[j] + x;                                  \
    } else {                                              \
      af[j] = x - af[j];                                  \
    }                                                     \
  }
  C4_IQ_INTER(2)
  C4_IQ_INTER(4)
  C4_IQ_INTER(8)
#undef C4_IQ_INTER
#pragma unroll
  for (int i = 0; i < kVec; i++) af[i] = af[i] * kDimRsqrt;
  constexpr float kFp4Max = 6.0f;
  const float eps_amax = kFp4Max * __builtin_bit_cast(float, 0x00800000u);
  float abs_max = eps_amax;
#pragma unroll
  for (int i = 0; i < kVec; i++) abs_max = fmaxf(abs_max, fabsf(af[i]));
  abs_max = fmaxf(mov_dpp<0xb1>(abs_max), abs_max);
  constexpr float kInvFp4Max = 1.0f / kFp4Max;
  const uint32_t u32 = __builtin_bit_cast(uint32_t, abs_max * kInvFp4Max);
  uint8_t scale_e8m0 = (u32 >> 23) & 0xff;
  if (scale_e8m0 != 0xff && (u32 & 0x7fffff)) scale_e8m0 += 1;
  const float scale_f32 = __builtin_bit_cast(float, static_cast<uint32_t>(scale_e8m0) << 23);
  if (row < a.m) {
    if (lane % 2 == 0) {  // store_scale_e8m0, Flydsl layout, 64 heads (4 m-tiles, no padding), 4 groups a row
      const int head = row & 63, group = col_offset / 32;
      const int tile_base = ((token * 4 + group) * 16 + (head & 15)) * 4;
      a.scale[tile_base + (head >> 4)] = scale_e8m0;
    }
    uint8_t* o = a.out + static_cast<int64_t>(row) * (kDim / 2) + col_offset / 2;
    *reinterpret_cast<u32x2*>(o) = u32x2{pack_fp4_x8(af, scale_f32), pack_fp4_x8(af + 8, scale_f32)};
  }
}

struct Blocks {
  uint32_t ci, cm, qk, iq;  // block counts of the roles, in this order
};

C4_KERNEL void c4_post_gemm_kernel(const __grid_constant__ Compress4PrefillParams ci,
                                   const __grid_constant__ C4IdxStoreParams cis,
                                   const __grid_constant__ Compress4PrefillParams cm,
                                   const __grid_constant__ C4StoreParams cms, const __grid_constant__ QKParams qk,
                                   const __grid_constant__ IQParams iq, const Blocks nb) {
  uint32_t b = blockIdx.x;
  if (b < nb.cm) {  // main compressor first: its state reads are the longest chain
    const uint32_t nc = (cm.num_compress * C4Trait<512>::kNumSplit + 3) / 4;
    if (b < nc) {
      flash_c4_prefill_role<512, float, float, float, false, bf16_t>(cm, b);
      c4_store_epilogue(cm, cms, b);
    } else {
      write_c4_prefill_role<512, float, float, float, false, bf16_t>(cm, b - nc);
    }
    return;
  }
  b -= nb.cm;
  if (b < nb.ci) {
    const uint32_t nc = (ci.num_compress * C4Trait<128>::kNumSplit + 3) / 4;
    if (b < nc) {
      flash_c4_prefill_role<128, float, float, bf16_t, false, bf16_t>(ci, b);
      c4_idx_store_epilogue(ci, cis, b);
    } else {
      write_c4_prefill_role<128, float, float, bf16_t, false, bf16_t>(ci, b - nc);
    }
    return;
  }
  b -= nb.ci;
  const int wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
  if (b < nb.qk) {
    const int w = b * 2 + wave;  // (row, head 0..15) Q waves, head 16 = the row's K wave
    const int m = w / (kNH + 1), h = w % (kNH + 1);
    if (m >= qk.R) return;
    if (h < kNH) q_wave(qk, m, h, lane);
    else if (qk.swa_nope != nullptr) k_wave(qk, m, lane);
    return;
  }
  b -= nb.qk;
  if (b < nb.iq) iq_wave(iq, b * 2 + wave, lane);
}

}  // namespace c4_post

struct C4PostGemm {
  static void run(
      // Q / KV norm + RoPE + SWA store (fused_qk_norm_rope_swa_store, fp8 two-pool, verify)
      const tvm::ffi::TensorView q, const tvm::ffi::TensorView kv, const tvm::ffi::TensorView k_weight,
      const tvm::ffi::TensorView cos_c, const tvm::ffi::TensorView sin_c, const tvm::ffi::TensorView positions,
      const tvm::ffi::TensorView q_out, const tvm::ffi::TensorView q_rope, const tvm::ffi::TensorView swa_nope,
      const tvm::ffi::TensorView swa_rope, const tvm::ffi::TensorView swa_loc, const double qk_eps,
      // indexer Q (aiter_q_indexer_fp4)
      const tvm::ffi::TensorView iq, const tvm::ffi::TensorView iq_cos, const tvm::ffi::TensorView iq_sin,
      const tvm::ffi::TensorView iq_positions, const tvm::ffi::TensorView iq_out, const tvm::ffi::TensorView iq_scale,
      // indexer compressor (prefill_fused_idxstore's operands)
      const tvm::ffi::TensorView ci_buf, const tvm::ffi::TensorView ci_in, const tvm::ffi::TensorView ci_out,
      const tvm::ffi::TensorView ci_ape, const tvm::ffi::TensorView ci_plan_c, const tvm::ffi::TensorView ci_plan_w,
      const tvm::ffi::TensorView ci_weight, const double ci_eps, const tvm::ffi::TensorView ci_cos,
      const tvm::ffi::TensorView ci_sin, const tvm::ffi::TensorView ci_out_loc, const tvm::ffi::TensorView ci_kv,
      const tvm::ffi::TensorView ci_ks, const int64_t ci_kv_block_size,
      // main compressor (prefill_fused_store's operands)
      const tvm::ffi::TensorView cm_buf, const tvm::ffi::TensorView cm_in, const tvm::ffi::TensorView cm_out,
      const tvm::ffi::TensorView cm_ape, const tvm::ffi::TensorView cm_plan_c, const tvm::ffi::TensorView cm_plan_w,
      const tvm::ffi::TensorView cm_weight, const double cm_eps, const tvm::ffi::TensorView cm_freqs,
      const tvm::ffi::TensorView cm_out_loc, const tvm::ffi::TensorView cm_kv, const tvm::ffi::TensorView cm_kv_rope) {
    using namespace host;
    using namespace c4_post;
    const auto device = q.device();
    const int32_t R = static_cast<int32_t>(positions.size(0));
    RuntimeCheck(q.size(0) == R && q.stride(q.dim() - 1) == 1, "q [R, 8192] rows");
    RuntimeCheck(kv.size(0) == R && kv.stride(1) == 1, "kv [R, 512] rows");
    RuntimeCheck(cos_c.stride(0) == 32 && sin_c.stride(0) == 32, "cos/sin [max_pos, 32] contiguous");
    RuntimeCheck(iq.size(0) == R * 64 && iq.stride(0) == 128, "indexer q [R * 64, 128] contiguous");
    RuntimeCheck(iq_cos.stride(0) == 32 && iq_sin.stride(0) == 32, "indexer cos/sin [rope_len, 32] contiguous");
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
    const IQParams iqp{
        .q = static_cast<const bf16_t*>(iq.data_ptr()),
        .cos = static_cast<const bf16_t*>(iq_cos.data_ptr()),
        .sin = static_cast<const bf16_t*>(iq_sin.data_ptr()),
        .positions = static_cast<const int64_t*>(iq_positions.data_ptr()),
        .out = static_cast<uint8_t*>(iq_out.data_ptr()),
        .scale = static_cast<uint8_t*>(iq_scale.data_ptr()),
        .m = R * 64,
    };
    const auto num_ci = static_cast<uint32_t>(ci_plan_c.size(0)), num_wi = static_cast<uint32_t>(ci_plan_w.size(0));
    const auto num_cm = static_cast<uint32_t>(cm_plan_c.size(0)), num_wm = static_cast<uint32_t>(cm_plan_w.size(0));
    const Compress4PrefillParams cip{
        .kv_buffer = ci_buf.data_ptr(),
        .kv_input = ci_in.data_ptr(),
        .kv_output = ci_out.data_ptr(),
        .score_bias = ci_ape.data_ptr(),
        .plan_c = static_cast<const PlanC*>(ci_plan_c.data_ptr()),
        .plan_w = static_cast<const PlanW*>(ci_plan_w.data_ptr()),
        .num_compress = num_ci,
        .num_write = num_wi,
    };
    const C4IdxStoreParams cisp{
        .weight = static_cast<const bf16_t*>(ci_weight.data_ptr()),
        .cos = static_cast<const bf16_t*>(ci_cos.data_ptr()),
        .sin = static_cast<const bf16_t*>(ci_sin.data_ptr()),
        .out_loc = static_cast<const int64_t*>(ci_out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(ci_kv.data_ptr()),
        .kscale = static_cast<uint8_t*>(ci_ks.data_ptr()),
        .eps = static_cast<float>(ci_eps),
        .rope_len = ci_cos.size(0),
        .out_loc_len = ci_out_loc.size(0),
        .kv_block_size = static_cast<int32_t>(ci_kv_block_size),
        .compress_ratio = 4,
    };
    const Compress4PrefillParams cmp{
        .kv_buffer = cm_buf.data_ptr(),
        .kv_input = cm_in.data_ptr(),
        .kv_output = cm_out.data_ptr(),
        .score_bias = cm_ape.data_ptr(),
        .plan_c = static_cast<const PlanC*>(cm_plan_c.data_ptr()),
        .plan_w = static_cast<const PlanW*>(cm_plan_w.data_ptr()),
        .num_compress = num_cm,
        .num_write = num_wm,
    };
    const C4StoreParams cmsp{
        .weight = static_cast<const float*>(cm_weight.data_ptr()),
        .freqs_cis = static_cast<const float*>(cm_freqs.data_ptr()),
        .out_loc = static_cast<const int64_t*>(cm_out_loc.data_ptr()),
        .kvcache = static_cast<uint8_t*>(cm_kv.data_ptr()),
        .kvcache_rope = static_cast<uint8_t*>(cm_kv_rope.data_ptr()),
        .eps = static_cast<float>(cm_eps),
        .compress_ratio = 4,
    };
    const Blocks nb{
        .ci = div_ceil(num_ci * C4Trait<128>::kNumSplit, 4u) + div_ceil(num_wi * C4Trait<128>::kNumSplit, 4u),
        .cm = div_ceil(num_cm * C4Trait<512>::kNumSplit, 4u) + div_ceil(num_wm * C4Trait<512>::kNumSplit, 4u),
        .qk = div_ceil(static_cast<uint32_t>(R) * (kNH + 1), 2u),
        .iq = div_ceil(static_cast<uint32_t>(R) * 8, 2u),
    };
    LaunchKernel(nb.ci + nb.cm + nb.qk + nb.iq, 128, device)(c4_post_gemm_kernel, cip, cisp, cmp, cmsp, qkp, iqp, nb);
  }
};

}  // namespace aklr_v4pro
}  // namespace sglang

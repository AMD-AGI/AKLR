// Lane-layout probes of the gfx950 F8F6F4 MFMAs (v_mfma_scale_f32_{16x16x128,32x32x64}_f8f6f4). One wave per
// block; block w puts a 1.0 in item q of lane group g of A for every row (g = w / 32, q = w % 32), so D tells
// which k of B, or which lane group's scale, that item meets.
//   pairing probe: A in format FA, B in FP4 laid out by the formula (lane l holds k = 32*(l/MN) + t in nibble t),
//                  B[k][j] = bit j of k for j < bits, 1 at j == bits: D[i][0..bits) spells the k the item meets.
//   scale probe:   A in format FA, B all FP8 1.0, scale_a of lane l = 2^(l / MN), scale_b = 1: D = 2^(k block).
#include <hip/hip_runtime.h>
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef float v16f __attribute__((ext_vector_type(16)));

// FA: 0 = fp8 e4m3, 2 = fp6 e2m3, 4 = fp4 e2m1 (the cbsz / blgp codes); items packed little-endian from bit 0
__device__ void put(v8i& r, int fa, int q) {
  int width = fa == 0 ? 8 : fa == 2 ? 6 : 4, one = fa == 0 ? 0x38 : fa == 2 ? 0x08 : 0x2;
  int bit = width * q, reg = bit / 32, sh = bit % 32;
  r[reg] |= (unsigned)one << sh;
  if (sh + width > 32) r[reg + 1] |= one >> (32 - sh);
}

template <int MN, int SCALE>
__global__ void probe(int fa, float* out) {
  const int w = blockIdx.x, l = threadIdx.x;
  const int g = w / 32, q = w % 32;
  v8i a = {0, 0, 0, 0, 0, 0, 0, 0}, b = {0, 0, 0, 0, 0, 0, 0, 0};
  if (l / MN == g) put(a, fa, q);
  const int j = l % MN, bits = (MN == 16) ? 7 : 6;
  if (!SCALE) {
    for (int t = 0; t < 32; ++t) {
      int k = 32 * (l / MN) + t;
      if ((j < bits) ? ((k >> j) & 1) : (j == bits)) put(b, 4, t);
    }
  } else {
    for (int r = 0; r < 8; ++r) b[r] = 0x38383838;
  }
  const int blgp = SCALE ? 0 : 4, sa = SCALE ? 127 + l / MN : 127;
  if (MN == 16) {
    v4f c = {0, 0, 0, 0};
    if (fa == 0) c = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c, 0, blgp, 0, sa, 0, 127);
    if (fa == 2) c = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c, 2, blgp, 0, sa, 0, 127);
    if (fa == 4) c = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(a, b, c, 4, blgp, 0, sa, 0, 127);
    for (int r = 0; r < 4; ++r) out[(w * 64 + l) * 16 + r] = c[r];
  } else {
    v16f c = {0};
    if (fa == 0) c = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a, b, c, 0, blgp, 0, sa, 0, 127);
    if (fa == 2) c = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a, b, c, 2, blgp, 0, sa, 0, 127);
    if (fa == 4) c = __builtin_amdgcn_mfma_scale_f32_32x32x64_f8f6f4(a, b, c, 4, blgp, 0, sa, 0, 127);
    for (int r = 0; r < 16; ++r) out[(w * 64 + l) * 16 + r] = c[r];
  }
}

extern "C" int launch(int mn, int scale, int fa, float* out) {
  if (mn == 16 && !scale) probe<16, 0><<<128, 64>>>(fa, out);
  if (mn == 16 && scale) probe<16, 1><<<128, 64>>>(fa, out);
  if (mn == 32 && !scale) probe<32, 0><<<64, 64>>>(fa, out);
  if (mn == 32 && scale) probe<32, 1><<<64, 64>>>(fa, out);
  return hipDeviceSynchronize();
}

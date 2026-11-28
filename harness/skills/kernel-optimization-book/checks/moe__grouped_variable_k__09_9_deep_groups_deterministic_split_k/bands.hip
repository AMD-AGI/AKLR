// Split-K band microbenchmark (no GEMM): a writer stores each tile's C (piece 0) and S-1 fp32 bands at C's pitch,
// all pieces of a tile on one XCD; a second kernel on the same stream folds the bands into C in ascending order.
// Writer: all pieces of a tile on its XCD, or (spread) piece p on XCD tile+p.
// Band store policy: 0 default, 1 nt, 2 sc1.  Fold: R workgroups per tile, on the writer's XCD (shift 0) or the next.
#include <hip/hip_runtime.h>
#define TM 128
#define TN 128
#define NXCD 8

template <int POL>
__device__ __forceinline__ void st4(float4* p, float4 f) {
  typedef float v4f __attribute__((ext_vector_type(4)));
  v4f v = {f.x, f.y, f.z, f.w};
  if constexpr (POL == 0) {
    *p = f;
  } else if constexpr (POL == 1) {
    asm volatile("global_store_dwordx4 %0, %1, off nt" :: "v"(p), "v"(v) : "memory");
  } else {
    asm volatile("global_store_dwordx4 %0, %1, off sc1" :: "v"(p), "v"(v) : "memory");
  }
}

// grid = tiles * S (tiles a multiple of 8). wg -> (tile, piece) with xcd(wg) = wg % 8 = tile % 8
template <int POL>
__global__ __launch_bounds__(256) void writer(float* C, float* bands, int N, int tilesN, int tiles, int S, int spread) {
  int wg = blockIdx.x;
  int xcd = wg % NXCD, slot = wg / NXCD;          // slot over (tile group, piece)
  int piece = slot % S, tg = slot / S;
  // spread: piece p of tile t runs on XCD (t + p) % 8 instead of t % 8
  int tile = tg * NXCD + (spread ? (xcd - piece % NXCD + NXCD) % NXCD : xcd);
  if (tile >= tiles) return;
  int tr = tile / tilesN, tc = tile % tilesN;
  size_t sizeC = (size_t)tiles * TM * TN;
  float* base = piece == 0 ? C : bands + (size_t)(piece - 1) * sizeC;
  int t = threadIdx.x;
  int c4 = t % (TN / 4), r0 = t / (TN / 4);        // 32 float4 columns, 8 rows per pass
  for (int r = r0; r < TM; r += 256 / (TN / 4)) {
    size_t off = (size_t)(tr * TM + r) * N + tc * TN + c4 * 4;
    float f = (float)(piece + 1) * 0.5f + (float)(r & 7);
    float4 v = make_float4(f, f + 1.f, f + 2.f, f + 3.f);
    if (piece == 0) st4<0>((float4*)(base + off), v);
    else st4<POL>((float4*)(base + off), v);
  }
}

// grid = tiles * R; wg -> (tile, part) with xcd(wg) = (tile + shift) % 8
__global__ __launch_bounds__(256) void fold(float* C, const float* bands, int N, int tilesN, int tiles, int S, int R, int shift) {
  int wg = blockIdx.x;
  int xcd = wg % NXCD, slot = wg / NXCD;
  int part = slot % R, tg = slot / R;
  int tile = tg * NXCD + ((xcd - shift + NXCD) % NXCD);
  if (tile >= tiles) return;
  int tr = tile / tilesN, tc = tile % tilesN;
  size_t sizeC = (size_t)tiles * TM * TN;
  int rows = TM / R;
  int t = threadIdx.x;
  int c4 = t % (TN / 4), r0 = t / (TN / 4);
  for (int r = r0; r < rows; r += 256 / (TN / 4)) {
    size_t off = (size_t)(tr * TM + part * rows + r) * N + tc * TN + c4 * 4;
    float4 a = *(const float4*)(C + off);
    for (int p = 1; p < S; ++p) {
      float4 b = *(const float4*)(bands + (size_t)(p - 1) * sizeC + off);
      a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
    }
    *(float4*)(C + off) = a;
  }
}

extern "C" int launch(int pol, float* C, float* bands, int M, int N, int S, int R, int shift, int spread, hipStream_t s) {
  int tilesN = N / TN, tiles = (M / TM) * tilesN;
  dim3 blk(256);
  int gw = ((tiles + NXCD - 1) / NXCD) * S * NXCD;
  if (pol == 0) writer<0><<<gw, blk, 0, s>>>(C, bands, N, tilesN, tiles, S, spread);
  else if (pol == 1) writer<1><<<gw, blk, 0, s>>>(C, bands, N, tilesN, tiles, S, spread);
  else writer<2><<<gw, blk, 0, s>>>(C, bands, N, tilesN, tiles, S, spread);
  int gf = ((tiles + NXCD - 1) / NXCD) * R * NXCD;
  fold<<<gf, blk, 0, s>>>(C, bands, N, tilesN, tiles, S, R, shift);
  return (int)hipGetLastError();
}

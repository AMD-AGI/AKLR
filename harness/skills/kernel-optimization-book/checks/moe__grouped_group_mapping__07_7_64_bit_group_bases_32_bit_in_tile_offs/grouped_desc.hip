// Minimal grouped-row readers through AMD buffer descriptors (gfx950), for checks of
// moe/grouped_group_mapping.md section 7. Rows of a [m_total, stride] 16-bit tensor, groups of rows.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define RSRC_W3 0x00020000

__device__ __forceinline__ unsigned short pattern(uint64_t row, unsigned col) {
  uint32_t h = (uint32_t)(row * 0x9E3779B1ull) ^ (uint32_t)(row >> 32) ^ (col * 0x85EBCA77u);
  h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 12;
  return (unsigned short)(h | 1);   // never 0: a zero read means "out of bounds"
}

__global__ void fill(unsigned short* x, uint64_t m_total, unsigned stride) {
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < m_total * stride;
       i += (uint64_t)gridDim.x * blockDim.x)
    x[i] = pattern(i / stride, (unsigned)(i % stride));
}

// mode 0: int32 base. one descriptor for the whole tensor, element index m_start*stride + r*stride + c in 32 bits.
// mode 1: 64-bit base. descriptor base = x + m_start*stride, num_records = M_g*stride*2, in-tile offset r*stride+c.
// mode 2: 64-bit base, bounded by the cumulative m_end*stride*2 (clamped to 32 bits) instead of the group's span.
// bad[g]: in-group loads that did not return the group's own data.
// leak[g]: loads of the overhang row M_g (a tile's row past the group's end) that returned nonzero (unbounded).
__global__ void scan(const unsigned short* x, const int* m_starts, int G, unsigned stride, int mode,
                     unsigned long long* bad, unsigned long long* leak) {
  int g = blockIdx.x;
  int m_start = m_starts[g], m_end = m_starts[g + 1], M_g = m_end - m_start;
  __amdgpu_buffer_rsrc_t r;
  if (mode == 0) {
    r = __builtin_amdgcn_make_buffer_rsrc((void*)x, (short)0, (int)0xFFFFFFFFu, RSRC_W3);
  } else {
    const unsigned short* base = x + (uint64_t)m_start * stride;
    uint64_t span = mode == 1 ? (uint64_t)M_g * stride * 2 : (uint64_t)m_end * stride * 2;
    unsigned nrec = span > 0xFFFFFFFFull ? 0xFFFFFFFFu : (unsigned)span;
    r = __builtin_amdgcn_make_buffer_rsrc((void*)base, (short)0, (int)nrec, RSRC_W3);
  }
  unsigned long long nbad = 0, nleak = 0;
  for (int row = blockIdx.y; row <= M_g; row += gridDim.y) {
    for (unsigned c = threadIdx.x; c < stride; c += blockDim.x) {
      unsigned off;
      if (mode == 0) off = ((unsigned)m_start * stride + (unsigned)row * stride + c) * 2u;  // wraps like int32
      else off = ((unsigned)row * stride + c) * 2u;
      unsigned short v = (unsigned short)__builtin_amdgcn_raw_buffer_load_b16(r, off, 0, 0);
      if (row < M_g) nbad += v != pattern((uint64_t)(m_start + row), c);
      else if (mode != 0) nleak += v != 0;
    }
  }
  if (nbad) atomicAdd(&bad[g], nbad);
  if (nleak) atomicAdd(&leak[g], nleak);
}

// One wave through an empty group's descriptor: base = x + base_off (bytes), num_records = M_g*span - tile_off
// computed in int32 (mode 0, unclamped: read as unsigned) or max(0, ...) (mode 1). Lane i loads 2 bytes at
// tile_off + dist + 2i.
__global__ void empty_group(const unsigned short* x, uint64_t base_off, int span_bytes, int tile_off, unsigned dist,
                            int clamp, unsigned short* out, unsigned* nrec_out) {
  int rec = span_bytes - tile_off;
  if (clamp) rec = rec > 0 ? rec : 0;
  rec = __builtin_amdgcn_readfirstlane(rec);
  __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)((const char*)x + base_off), (short)0, rec, RSRC_W3);
  out[threadIdx.x] = (unsigned short)__builtin_amdgcn_raw_buffer_load_b16(r, (unsigned)tile_off + dist + 2u * threadIdx.x, 0, 0);
  if (threadIdx.x == 0) *nrec_out = (unsigned)rec;
}

extern "C" {
int launch_fill(void* x, uint64_t m_total, unsigned stride) {
  hipLaunchKernelGGL(fill, dim3(8192), dim3(256), 0, 0, (unsigned short*)x, m_total, stride);
  return hipDeviceSynchronize();
}
int launch_scan(const void* x, const int* m_starts, int G, unsigned stride, int mode, int ysplit, void* bad, void* leak) {
  hipLaunchKernelGGL(scan, dim3(G, ysplit), dim3(256), 0, 0, (const unsigned short*)x, m_starts, G, stride, mode,
                     (unsigned long long*)bad, (unsigned long long*)leak);
  return hipDeviceSynchronize();
}
int launch_empty(const void* x, uint64_t base_off, int span_bytes, int tile_off, unsigned dist, int clamp, void* out, void* nrec) {
  hipLaunchKernelGGL(empty_group, dim3(1), dim3(64), 0, 0, (const unsigned short*)x, base_off, span_bytes, tile_off,
                     dist, clamp, (unsigned short*)out, (unsigned*)nrec);
  return hipDeviceSynchronize();
}
}

// E8M0 scale repack probe for moe/grouped_lowprec.md section 2, line 58 (E2, E3, E32).
// Input: row-major E8M0 scales [M][KSB] bytes (KSB = K/32, a multiple of 16). Output, per 64-row slab: dword
// (kgroup, row) = the 4 scale bytes k = 4*kgroup .. 4*kgroup+3 of that row, rows contiguous within a k-group (the
// slab transposed at dword granularity, the shape of a pack-4 MFMA scale layout). Each workgroup of BLK threads
// stages SLABS consecutive slabs into LDS (row pitch KSB/4 + 1 dwords), one barrier, then writes them out coalesced.
// Knobs: SLABS (slabs per workgroup), BLK (threads), READ4 (dwordx4 global reads instead of dword).
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef KSB
#define KSB 96
#endif
#ifndef SLABS
#define SLABS 1
#endif
#ifndef BLK
#define BLK 256
#endif
#ifndef READ4
#define READ4 0
#endif
#define KD (KSB / 4)          // dwords per row
#define PITCH (KD + 1)        // LDS row pitch, dwords
#define D (64 * KD)           // dwords per slab

extern "C" __global__ void __launch_bounds__(BLK) repack(const uint32_t* __restrict__ in, uint32_t* __restrict__ out) {
  __shared__ uint32_t lds[SLABS * 64 * PITCH];
  const long base = (long)blockIdx.x * SLABS * D;
  const int tid = threadIdx.x;
#if READ4
  const uint4* in4 = (const uint4*)(in + base);
  for (int i = tid; i < SLABS * D / 4; i += BLK) {
    uint4 v = in4[i];
    int row = (i * 4) / KD, c = (i * 4) % KD;  // KD % 4 == 0: a dwordx4 never crosses a row
    uint32_t* p = lds + row * PITCH + c;
    p[0] = v.x; p[1] = v.y; p[2] = v.z; p[3] = v.w;
  }
#else
  for (int i = tid; i < SLABS * D; i += BLK) lds[(i / KD) * PITCH + i % KD] = in[base + i];
#endif
  __syncthreads();
  for (int o = tid; o < SLABS * D; o += BLK) {
    int slab = o / D, rem = o % D, kg = rem / 64, r = rem % 64;
    out[base + o] = lds[(slab * 64 + r) * PITCH + kg];
  }
}

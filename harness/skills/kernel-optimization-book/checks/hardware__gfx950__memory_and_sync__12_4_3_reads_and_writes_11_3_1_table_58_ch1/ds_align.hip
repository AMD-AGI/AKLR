// Probe: what a DS op does on gfx950 when its 64/128-bit VGPR tuple starts at an odd register.
// The assembler refuses odd tuples, so the instruction is emitted as raw dwords (.long). One wave of 64 lanes;
// lane l owns 8 dwords of LDS at byte l*32, holding 0x50000 + index. Registers v40..v47 hold 0xAAAA0000 + r
// (read probes) or 0xC0DE0000 + r (write probes). Each probe prints, per lane, the 8 registers v40..v47 after
// a read, or the lane's 8 LDS dwords after a write, and main() classifies them.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>

#define AFILL(base) \
  "v_mov_b32 v51, " #base "+0\n v_accvgpr_write_b32 a40, v51\n" \
  "v_mov_b32 v51, " #base "+1\n v_accvgpr_write_b32 a41, v51\n" \
  "v_mov_b32 v51, " #base "+2\n v_accvgpr_write_b32 a42, v51\n" \
  "v_mov_b32 v51, " #base "+3\n v_accvgpr_write_b32 a43, v51\n" \
  "v_mov_b32 v51, " #base "+4\n v_accvgpr_write_b32 a44, v51\n" \
  "v_mov_b32 v51, " #base "+5\n v_accvgpr_write_b32 a45, v51\n" \
  "v_mov_b32 v51, " #base "+6\n v_accvgpr_write_b32 a46, v51\n" \
  "v_mov_b32 v51, " #base "+7\n v_accvgpr_write_b32 a47, v51\n"
#define FILL(base) \
  "v_mov_b32 v40, " #base "+0\n v_mov_b32 v41, " #base "+1\n v_mov_b32 v42, " #base "+2\n v_mov_b32 v43, " #base "+3\n" \
  "v_mov_b32 v44, " #base "+4\n v_mov_b32 v45, " #base "+5\n v_mov_b32 v46, " #base "+6\n v_mov_b32 v47, " #base "+7\n"

template <uint32_t W0, uint32_t W1, bool READ, bool ACC>
__global__ void probe(uint32_t* out) {
  __shared__ uint32_t lds[64 * 8];
  int t = threadIdx.x;
  for (int j = 0; j < 8; ++j) lds[t * 8 + j] = 0x50000 + t * 8 + j;
  __syncthreads();
  uint32_t addr = (uint32_t)(uintptr_t)(__attribute__((address_space(3))) uint32_t*)&lds[t * 8];
  uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
  if (READ && ACC) {
    asm volatile("v_mov_b32 v50, %8\n" FILL(0xBBBB0000) AFILL(0xAAAA0000) "s_waitcnt lgkmcnt(0)\n .long %9\n .long %10\n s_waitcnt lgkmcnt(0)\n"
                 "v_accvgpr_read_b32 %0, a40\n v_accvgpr_read_b32 %1, a41\n v_accvgpr_read_b32 %2, a42\n v_accvgpr_read_b32 %3, a43\n"
                 "v_accvgpr_read_b32 %4, a44\n v_accvgpr_read_b32 %5, a45\n v_accvgpr_read_b32 %6, a46\n v_accvgpr_read_b32 %7, a47\n"
                 : "=v"(r0), "=v"(r1), "=v"(r2), "=v"(r3), "=v"(r4), "=v"(r5), "=v"(r6), "=v"(r7)
                 : "v"(addr), "i"(W0), "i"(W1)
                 : "memory", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v50", "v51", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47");
    uint32_t r[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    for (int j = 0; j < 8; ++j) out[t * 8 + j] = r[j];
  } else if (READ) {
    asm volatile("v_mov_b32 v50, %8\n" FILL(0xAAAA0000) "s_waitcnt lgkmcnt(0)\n .long %9\n .long %10\n s_waitcnt lgkmcnt(0)\n"
                 "v_mov_b32 %0, v40\n v_mov_b32 %1, v41\n v_mov_b32 %2, v42\n v_mov_b32 %3, v43\n"
                 "v_mov_b32 %4, v44\n v_mov_b32 %5, v45\n v_mov_b32 %6, v46\n v_mov_b32 %7, v47\n"
                 : "=v"(r0), "=v"(r1), "=v"(r2), "=v"(r3), "=v"(r4), "=v"(r5), "=v"(r6), "=v"(r7)
                 : "v"(addr), "i"(W0), "i"(W1)
                 : "memory", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v50");
    uint32_t r[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    for (int j = 0; j < 8; ++j) out[t * 8 + j] = r[j];
  } else if (ACC) {
    asm volatile("v_mov_b32 v50, %0\n" FILL(0xBBBB0000) AFILL(0xC0DE0000) "s_waitcnt lgkmcnt(0)\n .long %1\n .long %2\n s_waitcnt lgkmcnt(0)\n"
                 :: "v"(addr), "i"(W0), "i"(W1)
                 : "memory", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v50", "v51", "a40", "a41", "a42", "a43", "a44", "a45", "a46", "a47");
    __syncthreads();
    for (int j = 0; j < 8; ++j) out[t * 8 + j] = lds[t * 8 + j];
  } else {
    asm volatile("v_mov_b32 v50, %0\n" FILL(0xC0DE0000) "s_waitcnt lgkmcnt(0)\n .long %1\n .long %2\n s_waitcnt lgkmcnt(0)\n"
                 :: "v"(addr), "i"(W0), "i"(W1)
                 : "memory", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v50");
    __syncthreads();
    for (int j = 0; j < 8; ++j) out[t * 8 + j] = lds[t * 8 + j];
  }
}

// Classify: for a read, the destination is the run of registers holding LDS words 0..n-1 of the lane in order;
// for a write, the source is the run of registers whose values landed at LDS words 0..n-1.
template <uint32_t W0, uint32_t W1, bool READ, bool ACC = false>
void go(const char* name, int n, uint32_t* d) {
  uint32_t h[512];
  hipMemset(d, 0, sizeof h);
  probe<W0, W1, READ, ACC><<<1, 64>>>(d);
  hipError_t e = hipDeviceSynchronize();
  if (e != hipSuccess) { printf("%s error %s\n", name, hipGetErrorString(e)); return; }
  hipMemcpy(h, d, sizeof h, hipMemcpyDeviceToHost);
  int first_counts[9] = {0};  // lanes whose data run starts at register 40+k (k=8: no clean run)
  int untouched_ok = 0;
  for (int l = 0; l < 64; ++l) {
    uint32_t* o = h + l * 8;
    int start = 8;
    for (int k = 0; k + n <= 8 && start == 8; ++k) {
      bool ok = true;
      for (int j = 0; j < n; ++j) {
        uint32_t want = READ ? 0x50000 + l * 8 + j : 0xC0DE0000 + k + j;
        uint32_t got = READ ? o[k + j] : o[j];
        ok &= got == want;
      }
      if (ok) start = k;
    }
    first_counts[start]++;
    // everything outside the run must be untouched
    bool clean = start < 8;
    for (int j = 0; j < 8 && clean; ++j) {
      if (READ && (j < start || j >= start + n)) clean &= o[j] == 0xAAAA0000u + j;
      if (!READ && j >= n) clean &= o[j] == 0x50000u + l * 8 + j;
    }
    untouched_ok += clean;
  }
  for (int k = 0; k < 9; ++k)
    if (first_counts[k]) printf("%s lanes %d run_start %d clean %d lane5 %08x %08x %08x %08x\n", name, first_counts[k],
                                k == 8 ? -1 : 40 + k, untouched_ok, h[40], h[41], h[42], h[43]);
}

int main() {
  uint32_t* d;
  hipMalloc(&d, 512 * 4);
  go<0xd8ec0000u, 0x28000032u, true>("ds_read_b64_v40", 2, d);
  go<0xd8ec0000u, 0x29000032u, true>("ds_read_b64_v41", 2, d);
  go<0xd9fe0000u, 0x28000032u, true>("ds_read_b128_v40", 4, d);
  go<0xd9fe0000u, 0x29000032u, true>("ds_read_b128_v41", 4, d);
  go<0xd89a0000u, 0x00002832u, false>("ds_write_b64_v40", 2, d);
  go<0xd89a0000u, 0x00002932u, false>("ds_write_b64_v41", 2, d);
  go<0xd9be0000u, 0x00002832u, false>("ds_write_b128_v40", 4, d);
  go<0xd9be0000u, 0x00002932u, false>("ds_write_b128_v41", 4, d);
  // ds_read2_b32 offset0:0 offset1:1: two 32-bit results, 64 bits of destination
  go<0xd86e0100u, 0x28000032u, true>("ds_read2_b32_v40", 2, d);
  go<0xd86e0100u, 0x29000032u, true>("ds_read2_b32_v41", 2, d);
  go<0xd9fc0000u, 0x28000032u, true>("ds_read_b96_v40", 3, d);
  go<0xd9fc0000u, 0x29000032u, true>("ds_read_b96_v41", 3, d);
  go<0xd9bc0000u, 0x00002832u, false>("ds_write_b96_v40", 3, d);
  go<0xd9bc0000u, 0x00002932u, false>("ds_write_b96_v41", 3, d);
  // ds_read2_b64 offset1:1 (8-byte units): lane words 0..3 in order
  go<0xd8ee0100u, 0x28000032u, true>("ds_read2_b64_v40", 4, d);
  go<0xd8ee0100u, 0x29000032u, true>("ds_read2_b64_v41", 4, d);
  // ACC bit (word0 bit 25) set: VDST is an AGPR for reads; does it also make DATA0 an AGPR for writes?
  go<0xdaec0000u, 0x28000032u, true, true>("ds_read_b64_a40", 2, d);
  go<0xdaec0000u, 0x29000032u, true, true>("ds_read_b64_a41", 2, d);
  go<0xda9a0000u, 0x00002832u, false, true>("ds_write_b64_acc_data_a40", 2, d);
  go<0xda9a0000u, 0x00002932u, false, true>("ds_write_b64_acc_data_a41", 2, d);
  go<0xda1a0000u, 0x00002832u, false, true>("ds_write_b32_acc_data_a40", 1, d);
  return 0;
}

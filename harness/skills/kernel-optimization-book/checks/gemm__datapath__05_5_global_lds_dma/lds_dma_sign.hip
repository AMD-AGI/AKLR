// Sign probes for gemm/datapath.md section 5: one wave, LDS (64 KiB) filled with -1, then one
// buffer_load_dwordx4 ... offen offset:OFF lds with M0 = M0V and voffset = lane*16 - VSUB. Source = arange + 1
// num_records = NREC bytes (so a 0 read back means the load returned zero: out of range).
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef int v4i __attribute__((ext_vector_type(4)));
#define STR2(x) #x
#define STR(x) STR2(x)
#ifndef OFF
#define OFF 0
#endif
#ifndef M0V
#define M0V 0
#endif
#ifndef NREC
#define NREC (1 << 20)
#endif
#ifndef VSUB
#define VSUB 0
#endif

extern "C" __global__ void __launch_bounds__(64) sign_probe(const int* src, int* out) {
  __shared__ int lds[16384];
  int lane = threadIdx.x;
  for (int i = lane; i < 16384; i += 64) ((volatile int*)lds)[i] = -1;
  __syncthreads();
  uint64_t a = (uint64_t)src;
  v4i rs;
  rs.x = __builtin_amdgcn_readfirstlane((int)(uint32_t)a);
  rs.y = __builtin_amdgcn_readfirstlane((int)(uint32_t)(a >> 32));
  rs.z = NREC;
  rs.w = 0x00020000;
  int voff = lane * 16 - VSUB;
  int base = __builtin_amdgcn_readfirstlane(M0V);
  asm volatile("s_mov_b32 m0, %0\n\tbuffer_load_dwordx4 %1, %2, 0 offen offset:" STR(OFF) " lds\n\ts_waitcnt vmcnt(0)"
               :: "s"(base), "v"(voff), "s"(rs) : "memory");
  __syncthreads();
  for (int i = lane; i < 16384; i += 64) out[i] = ((volatile int*)lds)[i];
}

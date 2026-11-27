// Probes for gemm/datapath.md §4 lines 140 (FLAT counts in vmcnt and lgkmcnt) and 148 (AGPR LDS data operands).
// One wave per launch. Built with hipcc --genco and launched from flatprobe.py through ctypes.
#include <hip/hip_runtime.h>

// A load of one dword per lane, then a wait, then s_memtime; the loaded register is copied right after the wait
// (before anything else drains), so a copy that still holds the sentinel shows the data was not there yet.
// Done twice on the same address: rec 0 = first read of the line in this launch, rec 1 = read again.
#define PROBE(NAME, LOAD, WAIT)                                                                          \
  extern "C" __global__ void NAME(const int* p, unsigned long long* ticks, int* seen) {                  \
    const int* a = p + threadIdx.x;                                                                      \
    for (int rep = 0; rep < 2; ++rep) {                                                                  \
      int v = 0x7eadbeef, w;                                                                             \
      unsigned long long t0, t1;                                                                         \
      asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_memtime %0\n\ts_waitcnt lgkmcnt(0)"              \
                   : "=s"(t0) : : "memory");                                                             \
      asm volatile(LOAD "\n\t" WAIT "\n\tv_mov_b32 %1, %0\n\ts_memtime %2\n\ts_waitcnt vmcnt(0) lgkmcnt(0)" \
                   : "+v"(v), "=&v"(w), "=&s"(t1) : "v"(a) : "memory");                                  \
      if (threadIdx.x == 0) ticks[rep] = t1 - t0;                                                        \
      seen[rep * 64 + threadIdx.x] = w;                                                                  \
    }                                                                                                    \
  }

PROBE(flat_lgkm, "flat_load_dword %0, %3", "s_waitcnt lgkmcnt(0)")
PROBE(global_lgkm, "global_load_dword %0, %3, off", "s_waitcnt lgkmcnt(0)")
PROBE(flat_vm, "flat_load_dword %0, %3", "s_waitcnt vmcnt(0)")
PROBE(global_vm, "global_load_dword %0, %3, off", "s_waitcnt vmcnt(0)")
PROBE(flat_both, "flat_load_dword %0, %3", "s_waitcnt vmcnt(0) lgkmcnt(0)")

// Line 148: a value goes AGPR -> ds_write -> LDS -> ds_read -> AGPR -> VGPR; out must equal in.
extern "C" __global__ void agpr_lds(const int* in, int* out) {
  __shared__ int lds[64 * 4];
  int x = in[threadIdx.x], y;
  unsigned addr = (unsigned)(size_t)(lds + 4 * threadIdx.x);
  asm volatile(
      "v_accvgpr_write_b32 a0, %1\n\t"
      "v_accvgpr_write_b32 a1, %1\n\t"
      "v_accvgpr_write_b32 a2, %1\n\t"
      "v_accvgpr_write_b32 a3, %1\n\t"
      "ds_write_b128 %2, a[0:3]\n\t"
      "s_waitcnt lgkmcnt(0)\n\t"
      "ds_read_b32 a4, %2 offset:8\n\t"
      "s_waitcnt lgkmcnt(0)\n\t"
      "v_accvgpr_read_b32 %0, a4"
      : "=v"(y) : "v"(x), "v"(addr) : "a0", "a1", "a2", "a3", "a4", "memory");
  out[threadIdx.x] = y;
}

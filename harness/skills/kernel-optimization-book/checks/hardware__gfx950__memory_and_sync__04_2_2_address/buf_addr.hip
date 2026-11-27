// Probes of the MUBUF address composition on gfx950 (memory_and_sync.md §2.2). One lane per test, results to out[t].
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((ext_vector_type(4)));

__device__ inline v4i rsrc(const void* base, unsigned stride, unsigned num_records) {
  unsigned long long b = (unsigned long long)base;
  v4i r;
  r.x = __builtin_amdgcn_readfirstlane((int)(b & 0xffffffffu));
  r.y = __builtin_amdgcn_readfirstlane((int)(((b >> 32) & 0xffffu) | ((stride & 0x3fffu) << 16)));
  r.z = __builtin_amdgcn_readfirstlane((int)num_records);
  r.w = __builtin_amdgcn_readfirstlane(0x00020000);   // data format 32, as aiter's raw buffers
  return r;
}

extern "C" __global__ void probe(const int* data, int* out, unsigned big) {
  if (threadIdx.x != 0) return;
  int v;
  // T0 idxen+offen: VADDR = index, VADDR+1 = offset; stride 16, index 3, offset 8, inst_offset 4 -> byte 60 -> dword 15
  { v4i r = rsrc(data, 16, 1024); unsigned long long a = 3ull | (8ull << 32);
    asm volatile("buffer_load_dword %0, %1, %2, 0 idxen offen offset:4\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(a), "s"(r)); out[0] = v; }
  // T1 idxen+offen with the values swapped (index 8, offset 4): byte 128+4+4=136 -> dword 34 (read in the other
  //    order: 4*16+8+4=76 -> dword 19)
  { v4i r = rsrc(data, 16, 1024); unsigned long long a = 8ull | (4ull << 32);
    asm volatile("buffer_load_dword %0, %1, %2, 0 idxen offen offset:4\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(a), "s"(r)); out[1] = v; }
  // T2 idxen only: index 5, stride 16, inst_offset 4 -> byte 84 -> dword 21
  { v4i r = rsrc(data, 16, 1024); unsigned idx = 5;
    asm volatile("buffer_load_dword %0, %1, %2, 0 idxen offset:4\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(idx), "s"(r)); out[2] = v; }
  // T3 offen only: VADDR = offset 40, inst_offset 8 -> byte 48 -> dword 12
  { v4i r = rsrc(data, 0, 4096); unsigned off = 40;
    asm volatile("buffer_load_dword %0, %1, %2, 0 offen offset:8\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(off), "s"(r)); out[3] = v; }
  // T4 neither (OFFEN=0): inst_offset 8 is still added -> dword 2
  { v4i r = rsrc(data, 0, 4096);
    asm volatile("buffer_load_dword %0, off, %1, 0 offset:8\n s_waitcnt vmcnt(0)" : "=v"(v) : "s"(r)); out[4] = v; }
  // T5 inst_offset at its 12-bit maximum: offset:4092 -> dword 1023
  { v4i r = rsrc(data, 0, 8192);
    asm volatile("buffer_load_dword %0, off, %1, 0 offset:4092\n s_waitcnt vmcnt(0)" : "=v"(v) : "s"(r)); out[5] = v; }
  // T6 SOFFSET as inline constant 64 -> dword 16
  { v4i r = rsrc(data, 0, 4096);
    asm volatile("buffer_load_dword %0, off, %1, 64\n s_waitcnt vmcnt(0)" : "=v"(v) : "s"(r)); out[6] = v; }
  // T7 SOFFSET in M0 = 128 -> dword 32
  { v4i r = rsrc(data, 0, 4096);
    asm volatile("s_mov_b32 m0, 128\n buffer_load_dword %0, off, %1, m0\n s_waitcnt vmcnt(0)" : "=v"(v) : "s"(r) : "m0"); out[7] = v; }
  // T8 VGPR offset unsigned: base = data+256 B, num_records 256, voffset 0xfffffffc.
  //    unsigned -> out of range -> 0; signed -> data[63]
  { v4i r = rsrc(data + 64, 0, 256); unsigned off = big;
    asm volatile("buffer_load_dword %0, %1, %2, 0 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(off), "s"(r)); out[8] = v; }
  // T9 SGPR offset unsigned: same descriptor, soffset 0xfffffffc in an SGPR, no VADDR
  { v4i r = rsrc(data + 64, 0, 256); int so = __builtin_amdgcn_readfirstlane((int)big);
    asm volatile("buffer_load_dword %0, off, %1, %2\n s_waitcnt vmcnt(0)" : "=v"(v) : "s"(r), "s"(so)); out[9] = v; }
  // T10 control of T8/T9: in-range offsets of the same descriptor, voffset 4 + soffset 8 -> data[64+3]
  { v4i r = rsrc(data + 64, 0, 256); unsigned off = 4; int so = __builtin_amdgcn_readfirstlane(8);
    asm volatile("buffer_load_dword %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(off), "s"(r), "s"(so)); out[10] = v; }
  // T11 inst_offset past 12 bits in hand-written asm: offset:4100 assembles without an error to the field value 4
  //    (4100 & 0xfff) -> data[1], not data[1025]
  { v4i r = rsrc(data, 0, 8192);
    asm volatile("buffer_load_dword %0, off, %1, 0 offset:4100\n s_waitcnt vmcnt(0)" : "=v"(v) : "s"(r)); out[11] = v; }
  // T12 (beside the statement: §9.1.7 "two LSBs ... ignored") offen voffset 6: dropped LSBs -> data[1] = 1001;
  //    an unaligned read -> bytes 6..9 = 0x03EA0000
  { v4i r = rsrc(data, 0, 4096); unsigned off = 6;
    asm volatile("buffer_load_dword %0, %1, %2, 0 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(off), "s"(r)); out[12] = v; }
}

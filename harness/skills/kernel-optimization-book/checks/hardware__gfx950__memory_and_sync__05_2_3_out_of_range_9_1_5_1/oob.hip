// Range-check probes of raw MUBUF descriptors on gfx950 (memory_and_sync.md §2.3). One wave; lane l addresses
// byte vbase + l*vstep through `offen`, with an SGPR soffset. src[i] = 1000 + i, so a 0 read is out of range;
// dst is pre-filled with -1, so a word still -1 after a store was dropped. out[l*4 + c] holds component c of lane l.
#include <hip/hip_runtime.h>
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v3i __attribute__((ext_vector_type(3)));
typedef int v2i __attribute__((ext_vector_type(2)));

__device__ inline v4i rsrc(const void* base, unsigned num_records, unsigned word3) {
  unsigned long long b = (unsigned long long)base;
  v4i r;
  r.x = __builtin_amdgcn_readfirstlane((int)(b & 0xffffffffu));
  r.y = __builtin_amdgcn_readfirstlane((int)((b >> 32) & 0xffffu));   // stride 0: raw
  r.z = __builtin_amdgcn_readfirstlane((int)num_records);
  r.w = __builtin_amdgcn_readfirstlane((int)word3);
  return r;
}

#define ARGS const int* src, int* dst, int* out, unsigned nr, unsigned vbase, unsigned vstep, int soff_in, unsigned word3
#define PRE  unsigned l = threadIdx.x; unsigned voff = vbase + l * vstep; \
             int soff = __builtin_amdgcn_readfirstlane(soff_in); v4i r = rsrc(src, nr, word3); v4i w = rsrc(dst, nr, word3);

extern "C" __global__ void load_x1(ARGS) { PRE int v;
  asm volatile("buffer_load_dword %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(voff), "s"(r), "s"(soff));
  out[l * 4] = v; }
extern "C" __global__ void load_x2(ARGS) { PRE v2i v;
  asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(voff), "s"(r), "s"(soff));
  out[l * 4] = v.x; out[l * 4 + 1] = v.y; }
extern "C" __global__ void load_x3(ARGS) { PRE v3i v;
  asm volatile("buffer_load_dwordx3 %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(voff), "s"(r), "s"(soff));
  out[l * 4] = v.x; out[l * 4 + 1] = v.y; out[l * 4 + 2] = v.z; }
extern "C" __global__ void load_x4(ARGS) { PRE v4i v;
  asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(voff), "s"(r), "s"(soff));
  out[l * 4] = v.x; out[l * 4 + 1] = v.y; out[l * 4 + 2] = v.z; out[l * 4 + 3] = v.w; }
extern "C" __global__ void load_fmt_xyzw(ARGS) { PRE v4i v;   // word3 must carry a 4-component format
  asm volatile("buffer_load_format_xyzw %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" : "=v"(v) : "v"(voff), "s"(r), "s"(soff));
  out[l * 4] = v.x; out[l * 4 + 1] = v.y; out[l * 4 + 2] = v.z; out[l * 4 + 3] = v.w; }

// stores: lane l writes 2000 + l*4 + c to component c; out = dst after the store, read back per lane slot
#define STORE_BODY(OP, T, ...) PRE T v = __VA_ARGS__; \
  asm volatile(OP " %0, %1, %2, %3 offen\n s_waitcnt vmcnt(0)" :: "v"(v), "v"(voff), "s"(w), "s"(soff) : "memory");
extern "C" __global__ void store_x1(ARGS) { STORE_BODY("buffer_store_dword", int, (int)(2000 + l * 4)) }
extern "C" __global__ void store_x2(ARGS) { STORE_BODY("buffer_store_dwordx2", v2i, (v2i){(int)(2000 + l * 4), (int)(2001 + l * 4)}) }
extern "C" __global__ void store_x3(ARGS) { STORE_BODY("buffer_store_dwordx3", v3i, (v3i){(int)(2000 + l * 4), (int)(2001 + l * 4), (int)(2002 + l * 4)}) }
extern "C" __global__ void store_x4(ARGS) { STORE_BODY("buffer_store_dwordx4", v4i, (v4i){(int)(2000 + l * 4), (int)(2001 + l * 4), (int)(2002 + l * 4), (int)(2003 + l * 4)}) }

// LDS DMA forms: lane l's data lands at M0 + l*4 (dword) or M0 + l*16 (dwordx4); LDS pre-filled with -1
__shared__ int lds_buf[64 * 4];
extern "C" __global__ void load_x1_lds(ARGS) { PRE
  for (int i = l; i < 256; i += 64) lds_buf[i] = -1;
  __syncthreads();
  unsigned m0 = __builtin_amdgcn_readfirstlane((unsigned)(unsigned long long)(void*)lds_buf);
  asm volatile("s_mov_b32 m0, %3\n buffer_load_dword %0, %1, %2 offen lds\n s_waitcnt vmcnt(0)"
               :: "v"(voff), "s"(r), "s"(soff), "s"(m0) : "m0", "memory");
  __syncthreads();
  out[l * 4] = lds_buf[l]; }
extern "C" __global__ void load_x4_lds(ARGS) { PRE
  for (int i = l; i < 256; i += 64) lds_buf[i] = -1;
  __syncthreads();
  unsigned m0 = __builtin_amdgcn_readfirstlane((unsigned)(unsigned long long)(void*)lds_buf);
  asm volatile("s_mov_b32 m0, %3\n buffer_load_dwordx4 %0, %1, %2 offen lds\n s_waitcnt vmcnt(0)"
               :: "v"(voff), "s"(r), "s"(soff), "s"(m0) : "m0", "memory");
  __syncthreads();
  for (int c = 0; c < 4; c++) out[l * 4 + c] = lds_buf[l * 4 + c]; }

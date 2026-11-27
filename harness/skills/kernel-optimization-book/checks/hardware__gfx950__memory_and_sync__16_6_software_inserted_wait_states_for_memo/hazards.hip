// Probes of ISA ch04 Table 11 hazards on gfx950. Each probe is ONE inline-asm block, so the compiler's hazard
// recognizer places no s_nop inside it; the binary is checked by disassembly in check_1.py. NOPS = wait states
// (s_nop 0 each) between the writer and the reader. Output lines: probe nops blocks threads wrong total.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <string>
typedef int v4i __attribute__((ext_vector_type(4)));

__device__ inline v4i rsrc_of(const void* buf) {
  v4i r; unsigned long long a = (unsigned long long)buf;
  r.x = (int)(a & 0xffffffffu); r.y = (int)((a >> 32) & 0xffff); r.z = 0x7ffffff0; r.w = 0x00020000;
  return r;
}

// VALU (v_readfirstlane) writes the SGPR used as buffer soffset; buffer_load reads it. The SGPR holds 0 before,
// 1024 bytes after. VAR 0: VALU writer; VAR 1: SALU writer (s_mov, hardware-checked: the control).
template <int NOPS, int VAR>
__global__ void sgpr_soffset_load(const int* buf, int* out) {
  v4i rsrc = rsrc_of(buf);
  int voff = threadIdx.x * 4, vs = 1024, d, s;
  if (VAR == 0)
    asm volatile("s_mov_b32 %[s], 0\n v_readfirstlane_b32 %[s], %[vs]\n .rept %c[n]\n s_nop 0\n .endr\n"
                 "buffer_load_dword %[d], %[vo], %[r], %[s] offen\n s_waitcnt vmcnt(0)\n"
                 : [d] "=&v"(d), [s] "=&s"(s) : [vo] "v"(voff), [r] "s"(rsrc), [vs] "v"(vs), [n] "i"(NOPS) : "memory");
  else
    asm volatile("s_mov_b32 %[s], 0\n s_nop 4\n s_mov_b32 %[s], 1024\n .rept %c[n]\n s_nop 0\n .endr\n"
                 "buffer_load_dword %[d], %[vo], %[r], %[s] offen\n s_waitcnt vmcnt(0)\n"
                 : [d] "=&v"(d), [s] "=&s"(s) : [vo] "v"(voff), [r] "s"(rsrc), [n] "i"(NOPS) : "memory");
  out[blockIdx.x * blockDim.x + threadIdx.x] = (d != 256 + (int)threadIdx.x);
}

// VALU (two v_readfirstlane) writes the SGPR pair used as global_load saddr. Before: base of buf; after: buf+1024 B.
template <int NOPS>
__global__ void sgpr_saddr_load(const int* buf, int* out) {
  unsigned long long a = (unsigned long long)buf, b = a + 1024;
  int lo = (int)(b & 0xffffffffu), hi = (int)(b >> 32), voff = threadIdx.x * 4, d;
  asm volatile("s_mov_b32 s20, %[alo]\n s_mov_b32 s21, %[ahi]\n s_nop 4\n"
               "v_readfirstlane_b32 s20, %[lo]\n v_readfirstlane_b32 s21, %[hi]\n .rept %c[n]\n s_nop 0\n .endr\n"
               "global_load_dword %[d], %[vo], s[20:21]\n s_waitcnt vmcnt(0)\n"
               : [d] "=&v"(d) : [vo] "v"(voff), [lo] "v"(lo), [hi] "v"(hi), [alo] "s"((int)(a & 0xffffffffu)),
                 [ahi] "s"((int)(a >> 32)), [n] "i"(NOPS) : "memory", "s20", "s21");
  out[blockIdx.x * blockDim.x + threadIdx.x] = (d != 256 + (int)threadIdx.x);
}

// A store, then VALU v_mov overwrites its data VGPRs v[8:11] with -1. Wrong = a stored dword that is not 11/22/33/44.
// VAR 0 global_store_dwordx4 vaddr; 1 global_store_dwordx4 saddr; 2 buffer_store_dwordx4 SGPR soffset;
// 3 buffer_store_dwordx4 inline-constant soffset 0; 4 global_store_dwordx2; 5 global_store_dword;
// 6 global_store_dwordx3; 7 global_store_dwordx4, data overwritten by ds_read_b128 (a non-VALU writer)
template <int NOPS, int VAR>
__global__ void store_overwrite(int* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int* p = out + 4 * i;
  v4i rsrc = rsrc_of(out);
  int voff = 16 * i, so = 0;
  unsigned long long base = (unsigned long long)out;
  __shared__ int lds[4 * 1024];
  lds[threadIdx.x] = -1; lds[threadIdx.x + blockDim.x] = -1; lds[threadIdx.x + 2 * blockDim.x] = -1; lds[threadIdx.x + 3 * blockDim.x] = -1;
  __syncthreads();
  int ldsaddr = 0;
#define PRE "v_mov_b32 v8, 11\n v_mov_b32 v9, 22\n v_mov_b32 v10, 33\n v_mov_b32 v11, 44\n s_nop 4\n"
#define POST " .rept %c[n]\n s_nop 0\n .endr\n v_mov_b32 v8, -1\n v_mov_b32 v9, -1\n v_mov_b32 v10, -1\n v_mov_b32 v11, -1\n s_waitcnt vmcnt(0)\n"
#define CLOB : "memory", "v8", "v9", "v10", "v11"
  if (VAR == 0) asm volatile(PRE "global_store_dwordx4 %[p], v[8:11], off\n" POST :: [p] "v"(p), [n] "i"(NOPS) CLOB);
  if (VAR == 1) asm volatile(PRE "global_store_dwordx4 %[vo], v[8:11], %[b]\n" POST :: [vo] "v"(voff), [b] "s"(base), [n] "i"(NOPS) CLOB);
  if (VAR == 2) asm volatile("s_mov_b32 %[s], 0\n" PRE "buffer_store_dwordx4 v[8:11], %[vo], %[r], %[s] offen\n" POST
                             :: [vo] "v"(voff), [r] "s"(rsrc), [s] "s"(so), [n] "i"(NOPS) CLOB);
  if (VAR == 3) asm volatile(PRE "buffer_store_dwordx4 v[8:11], %[vo], %[r], 0 offen\n" POST :: [vo] "v"(voff), [r] "s"(rsrc), [n] "i"(NOPS) CLOB);
  if (VAR == 4) asm volatile(PRE "global_store_dwordx2 %[p], v[8:9], off\n global_store_dwordx2 %[p], v[10:11], off offset:8\n" POST :: [p] "v"(p), [n] "i"(NOPS) CLOB);
  if (VAR == 5) asm volatile(PRE "global_store_dword %[p], v8, off\n global_store_dword %[p], v9, off offset:4\n global_store_dword %[p], v10, off offset:8\n global_store_dword %[p], v11, off offset:12\n" POST :: [p] "v"(p), [n] "i"(NOPS) CLOB);
  if (VAR == 6) asm volatile(PRE "global_store_dword %[p], v11, off offset:12\n global_store_dwordx3 %[p], v[8:10], off\n" POST :: [p] "v"(p), [n] "i"(NOPS) CLOB);
  if (VAR == 7) asm volatile(PRE "global_store_dwordx4 %[p], v[8:11], off\n .rept %c[n]\n s_nop 0\n .endr\n ds_read_b128 v[8:11], %[l]\n s_waitcnt vmcnt(0) lgkmcnt(0)\n"
                             :: [p] "v"(p), [l] "v"(ldsaddr), [n] "i"(NOPS) CLOB);
}

// SALU writes VCC by name (s_mov_b64 vcc, 0) after a v_cmp made it non-zero; then s_cbranch_vccz. The branch must
// be taken (VCCZ=1); wrong = it fell through. On gfx9 VCC has only one encoding (SDST 106), so "the SGPRs that
// happen to hold VCC" of ch03 3.9 cannot be written as a different operand.
template <int NOPS>
__global__ void salu_vcc_branch(const int*, int* out) {
  int r;
  asm volatile("v_mov_b32 %[r], 0\n v_cmp_eq_u32 vcc, %[r], %[r]\n s_nop 4\n s_mov_b64 vcc, 0\n .rept %c[n]\n s_nop 0\n .endr\n"
               "s_cbranch_vccz 1f\n v_mov_b32 %[r], 1\n 1:\n" : [r] "=&v"(r) : [n] "i"(NOPS) : "vcc");
  out[blockIdx.x * blockDim.x + threadIdx.x] = r;
}

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("hip error %s\n", hipGetErrorString(e)); exit(1);} } while (0)
static const int REPS = 10;
static int *gbuf, *gout;

static std::string count_load(void (*k)(const int*, int*), int blocks, int t) {
  std::string tot; std::vector<int> h((size_t)blocks * t);
  for (int r = 0; r < REPS; r++) {
    k<<<blocks, t>>>(gbuf, gout); CK(hipGetLastError());
    CK(hipMemcpy(h.data(), gout, h.size() * 4, hipMemcpyDeviceToHost));
    long c = 0; for (int v : h) c += v;
    tot += (r ? "," : "") + std::to_string(c);
  }
  return tot;
}
static std::string count_store(void (*k)(int*), int blocks, int t) {
  std::string tot; std::vector<int> h((size_t)blocks * t * 4);
  for (int r = 0; r < REPS; r++) {
    CK(hipMemset(gout, 0, h.size() * 4));
    k<<<blocks, t>>>(gout); CK(hipGetLastError());
    CK(hipMemcpy(h.data(), gout, h.size() * 4, hipMemcpyDeviceToHost));
    long c = 0;
    for (size_t i = 0; i < h.size(); i += 4) c += (h[i] != 11) + (h[i + 1] != 22) + (h[i + 2] != 33) + (h[i + 3] != 44);
    tot += (r ? "," : "") + std::to_string(c);
  }
  return tot;
}

#define LOADS(N) \
  { const char* nm[2] = {"valu_sgpr_soffset_load", "salu_sgpr_soffset_load"}; \
    void (*k[2])(const int*, int*) = {sgpr_soffset_load<N, 0>, sgpr_soffset_load<N, 1>}; \
    for (int v = 0; v < 2; v++) printf("%s %d %d %d %s %ld\n", nm[v], N, B, T, count_load(k[v], B, T).c_str(), (long)B * T); \
    printf("valu_sgpr_saddr_load %d %d %d %s %ld\n", N, B, T, count_load(sgpr_saddr_load<N>, B, T).c_str(), (long)B * T); }
#define STORES(N) \
  { const char* nm[8] = {"store_x4_vaddr", "store_x4_saddr", "buffer_store_x4_sgpr_soffset", "buffer_store_x4_const_soffset", \
                         "store_x2", "store_x1", "store_x3", "store_x4_ds_read_overwrite"}; \
    void (*k[8])(int*) = {store_overwrite<N, 0>, store_overwrite<N, 1>, store_overwrite<N, 2>, store_overwrite<N, 3>, \
                          store_overwrite<N, 4>, store_overwrite<N, 5>, store_overwrite<N, 6>, store_overwrite<N, 7>}; \
    for (int v = 0; v < 8; v++) printf("%s %d %d %d %s %ld\n", nm[v], N, B, T, count_store(k[v], B, T).c_str(), (long)B * T * 4); }

int main() {
  std::vector<int> hb(1 << 20); for (size_t i = 0; i < hb.size(); i++) hb[i] = (int)i;
  CK(hipMalloc(&gbuf, hb.size() * 4)); CK(hipMemcpy(gbuf, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
  CK(hipMalloc(&gout, (size_t)8192 * 256 * 16));
  // occupancy: one wave per CU (256x64), one wave per SIMD (256x256), full (8192x256)
  int cfg[3][2] = {{256, 64}, {256, 256}, {8192, 256}};
  for (auto& c : cfg) {
    int B = c[0], T = c[1];
    LOADS(0) LOADS(1) LOADS(2) LOADS(3) LOADS(4) LOADS(5)
    STORES(0) STORES(1) STORES(2)
    printf("salu_vcc_vccz 0 %d %d %s %ld\n", B, T, count_load(salu_vcc_branch<0>, B, T).c_str(), (long)B * T);
  }
  return 0;
}

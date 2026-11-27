// Hazard probes for ISA Table 11 rows: run each first/second pair with N s_nop wait states between them
// and count lanes that saw the stale value.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
#define STR2(x) #x
#define STR(x) STR2(x)
#define NOP0 ""
#define NOP1 "s_nop 0\n"
#define NOP2 "s_nop 1\n"
#define NOP3 "s_nop 2\n"
#define NOP4 "s_nop 3\n"
#define NOP5 "s_nop 4\n"

// Row "VALU writes SGPR -> VMEM reads that SGPR" (5): s90 = 0, then v_readfirstlane s90 <- K*4, then buffer_load
// with soffset = s90. Old value -> out = lane index; new value -> lane + K.
#define SGPR_PROBE(N, NOPS) \
__global__ void sgpr_probe_##N(const unsigned* buf, unsigned* out, unsigned* bad, unsigned koff) { \
  unsigned long long p = (unsigned long long)buf; \
  u32x4 desc = {(unsigned)p, (unsigned)(p >> 32), 0xffffffffu, 0x00020000u}; \
  unsigned voff = threadIdx.x * 4u; unsigned r; \
  asm volatile("s_mov_b32 s90, 0\n" \
               "v_readfirstlane_b32 s90, %2\n" NOPS \
               "buffer_load_dword %0, %1, %3, s90 offen\n" \
               "s_waitcnt vmcnt(0)\n" : "=&v"(r) : "v"(voff), "v"(koff), "s"(desc) : "s90", "memory"); \
  if (r != threadIdx.x + koff / 4u) atomicAdd(bad, 1u); \
}
SGPR_PROBE(0, NOP0) SGPR_PROBE(1, NOP1) SGPR_PROBE(2, NOP2) SGPR_PROBE(3, NOP3) SGPR_PROBE(4, NOP4) SGPR_PROBE(5, NOP5)

// Rows "global/buffer store x4 -> (VALU) write VGPRs holding writedata" (1 / 2): store v[40:43] = val, then
// overwrite v40 at once; the stored dword 0 must still be val.
#define STORE_PROBE(N, NOPS) \
__global__ void store_probe_##N(unsigned* out, unsigned* bad) { \
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x; unsigned* dst = out + 4ull * i; unsigned val = i + 1u; \
  asm volatile("v_mov_b32 v40, %1\nv_mov_b32 v41, %1\nv_mov_b32 v42, %1\nv_mov_b32 v43, %1\n" \
               "global_store_dwordx4 %0, v[40:43], off\n" NOPS \
               "v_mov_b32 v40, 0xdeadbeef\n" \
               "s_waitcnt vmcnt(0)\n" :: "v"(dst), "v"(val) : "v40", "v41", "v42", "v43", "memory"); \
  __syncthreads(); \
  if (dst[0] != val) atomicAdd(bad, 1u); \
}
STORE_PROBE(0, NOP0) STORE_PROBE(1, NOP1) STORE_PROBE(2, NOP2)
// Same with a buffer_store_dwordx4 (SGPR soffset form, which the note says needs no wait states).
#define BSTORE_PROBE(N, NOPS) \
__global__ void bstore_probe_##N(unsigned* out, unsigned* bad) { \
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x; unsigned val = i + 1u; \
  unsigned long long p = (unsigned long long)(out + 4ull * blockIdx.x * blockDim.x); \
  u32x4 desc = {(unsigned)p, (unsigned)(p >> 32), 0xffffffffu, 0x00020000u}; unsigned voff = threadIdx.x * 16u; \
  asm volatile("v_mov_b32 v40, %1\nv_mov_b32 v41, %1\nv_mov_b32 v42, %1\nv_mov_b32 v43, %1\n" \
               "buffer_store_dwordx4 v[40:43], %0, %2, 0 offen\n" NOPS \
               "v_mov_b32 v40, 0xdeadbeef\n" \
               "s_waitcnt vmcnt(0)\n" :: "v"(voff), "v"(val), "s"(desc) : "v40", "v41", "v42", "v43", "memory"); \
  __syncthreads(); \
  if (out[4ull * i] != val) atomicAdd(bad, 1u); \
}
BSTORE_PROBE(0, NOP0) BSTORE_PROBE(1, NOP1) BSTORE_PROBE(2, NOP2)
// Same buffer store with soffset in an SGPR (s91 = 0): the note says this form needs no wait states.
#define SSTORE_PROBE(N, NOPS) SSTORE_GEN(N, NOPS, "v40")
#define SSTORE_GEN(N, NOPS, REG) \
__global__ void sstore_probe_##N(unsigned* out, unsigned* bad) { \
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x; unsigned val = i + 1u; \
  unsigned long long p = (unsigned long long)(out + 4ull * blockIdx.x * blockDim.x); \
  u32x4 desc = {(unsigned)p, (unsigned)(p >> 32), 0xffffffffu, 0x00020000u}; unsigned voff = threadIdx.x * 16u; \
  asm volatile("s_mov_b32 s91, 0\nv_mov_b32 v40, %1\nv_mov_b32 v41, %1\nv_mov_b32 v42, %1\nv_mov_b32 v43, %1\n" \
               "buffer_store_dwordx4 v[40:43], %0, %2, s91 offen\n" NOPS \
               "v_mov_b32 " REG ", 0xdeadbeef\n" \
               "s_waitcnt vmcnt(0)\n" :: "v"(voff), "v"(val), "s"(desc) : "s91", "v40", "v41", "v42", "v43", "v44", "memory"); \
  __syncthreads(); \
  if (out[4ull * i] != val) atomicAdd(bad, 1u); \
}
SSTORE_PROBE(0, NOP0) SSTORE_PROBE(1, NOP1) SSTORE_PROBE(2, NOP2)
// Control: same store, the next VALU writes v44 (not store data): a failure here would be the address path.
SSTORE_GEN(ctl, NOP0, "v44")

#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { printf("ERR %s\n", hipGetErrorString(e)); exit(1);} } while (0)
int main(int argc, char** argv) {
  int reps = argc > 1 ? atoi(argv[1]) : 20; const int blocks = 2048, threads = 256;
  unsigned *buf, *out, *bad; size_t nbuf = 1 << 20;
  CK(hipMalloc(&buf, nbuf * 4)); CK(hipMalloc(&out, (size_t)blocks * threads * 16)); CK(hipMalloc(&bad, 4));
  unsigned* h = (unsigned*)malloc(nbuf * 4); for (size_t i = 0; i < nbuf; i++) h[i] = i;
  CK(hipMemcpy(buf, h, nbuf * 4, hipMemcpyHostToDevice));
  typedef void (*SP)(const unsigned*, unsigned*, unsigned*, unsigned);
  SP sp[6] = {sgpr_probe_0, sgpr_probe_1, sgpr_probe_2, sgpr_probe_3, sgpr_probe_4, sgpr_probe_5};
  typedef void (*ST)(unsigned*, unsigned*);
  ST st[3] = {store_probe_0, store_probe_1, store_probe_2}, bs[3] = {bstore_probe_0, bstore_probe_1, bstore_probe_2},
     ss[3] = {sstore_probe_0, sstore_probe_1, sstore_probe_2};
  ST* kinds[3] = {st, bs, ss};
  const char* names[3] = {"global_store_x4_valu_overwrite", "buffer_store_x4_imm_soffset_valu_overwrite",
                          "buffer_store_x4_sgpr_soffset_valu_overwrite"};
  double total = (double)blocks * threads * reps;
  for (int n = 0; n < 6; n++) { unsigned b = 0; CK(hipMemset(bad, 0, 4));
    for (int r = 0; r < reps; r++) hipLaunchKernelGGL(sp[n], dim3(blocks), dim3(threads), 0, 0, buf, out, bad, 4096u * 4u);
    CK(hipDeviceSynchronize()); CK(hipMemcpy(&b, bad, 4, hipMemcpyDeviceToHost));
    printf("sgpr_vmem nops=%d bad=%u lanes=%.0f\n", n, b, total); }
  for (int k = 0; k < 3; k++) for (int n = 0; n < 3; n++) { unsigned b = 0; CK(hipMemset(bad, 0, 4));
    for (int r = 0; r < reps; r++) hipLaunchKernelGGL(kinds[k][n], dim3(blocks), dim3(threads), 0, 0, out, bad);
    CK(hipDeviceSynchronize()); CK(hipMemcpy(&b, bad, 4, hipMemcpyDeviceToHost));
    printf("%s nops=%d bad=%u lanes=%.0f\n", names[k], n, b, total); }
  { unsigned b = 0; CK(hipMemset(bad, 0, 4));
    for (int r = 0; r < reps; r++) hipLaunchKernelGGL(sstore_probe_ctl, dim3(blocks), dim3(threads), 0, 0, out, bad);
    CK(hipDeviceSynchronize()); CK(hipMemcpy(&b, bad, 4, hipMemcpyDeviceToHost));
    printf("buffer_store_x4_sgpr_soffset_overwrite_other_vgpr nops=0 bad=%u lanes=%.0f\n", b, total); }
  return 0;
}

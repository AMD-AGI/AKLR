// What the compiler does on its own: a VALU-written SGPR (readfirstlane of a loaded value) used at once as a
// buffer load's soffset, and an x4 store whose data VGPRs are overwritten by the next VALU.
#include <hip/hip_runtime.h>
typedef unsigned u4 __attribute__((ext_vector_type(4)));
__global__ void rfl_soffset(const unsigned* buf, const unsigned* offs, unsigned* out) {
  __amdgpu_buffer_rsrc_t r = __builtin_amdgcn_make_buffer_rsrc((void*)buf, 0, 0x7fffffff, 0x00020000);
  unsigned s = __builtin_amdgcn_readfirstlane(offs[threadIdx.x]);
  out[threadIdx.x] = __builtin_amdgcn_raw_buffer_load_b32(r, threadIdx.x * 4, s, 0);
}
__global__ void store_x4_reuse(u4* out, const unsigned* in) {
  unsigned x = in[threadIdx.x];
  u4 v = {x, x + 1, x + 2, x + 3};
  out[threadIdx.x] = v;
  u4 w = {x * 3, x * 5, x * 7, x * 9};
  out[threadIdx.x + 256] = w;
}

"""A one-instruction LDS microbenchmark: every lane of every wave issues the same ds_read/ds_write instruction
ITER*8 times at a per-lane dword address chosen by `pattern`; the kernel's time is set by the LDS pipe's passes."""
import hashlib, os, tempfile
os.environ["PYTORCH_ROCM_ARCH"] = "gfx950"
import torch
from torch.utils.cpp_extension import load_inline

ITER = 512
# patterns: lane l -> dword index
PATTERNS = {"l": 0, "2l": 1, "4l": 2, "32l": 3, "64l": 4, "32l+(l>>1)": 5, "32l+(l&31)": 6}
OPS = {"read_b32": 0, "write_b32": 1, "read_b64": 2, "write_b64": 3}

CPP = "void lds_bench(torch::Tensor out, int64_t op, int64_t pattern, int64_t blocks, int64_t threads);"
HIP = r"""
#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#define ITER %d
__device__ __forceinline__ unsigned dword_of(int l, int p) {
  switch (p) {
    case 0: return l; case 1: return 2*l; case 2: return 4*l; case 3: return 32*l; case 4: return 64*l;
    case 5: return 32*l + (l>>1); default: return 32*l + (l&31);
  }
}
template <int OP>
__global__ void __launch_bounds__(1024) k(unsigned* out, int p) {
  __shared__ unsigned smem[64*64*2 + 64];
  int l = threadIdx.x & 63;
  for (int i = threadIdx.x; i < 64*64*2 + 64; i += blockDim.x) smem[i] = i;
  __syncthreads();
  unsigned a = dword_of(l, p) * 4u;          // byte address in LDS; smem is the only LDS variable, at offset 0
  unsigned acc = 0;
  unsigned long long acc2 = 0;
  for (int it = 0; it < ITER; ++it) {
    if (OP == 0) {
      unsigned r0,r1,r2,r3,r4,r5,r6,r7;
      asm volatile("ds_read_b32 %%0, %%8\n ds_read_b32 %%1, %%8\n ds_read_b32 %%2, %%8\n ds_read_b32 %%3, %%8\n"
                   "ds_read_b32 %%4, %%8\n ds_read_b32 %%5, %%8\n ds_read_b32 %%6, %%8\n ds_read_b32 %%7, %%8\n"
                   "s_waitcnt lgkmcnt(0)"
                   : "=v"(r0),"=v"(r1),"=v"(r2),"=v"(r3),"=v"(r4),"=v"(r5),"=v"(r6),"=v"(r7) : "v"(a) : "memory");
      acc += r0^r1^r2^r3^r4^r5^r6^r7;
    } else if (OP == 1) {
      asm volatile("ds_write_b32 %%0, %%1\n ds_write_b32 %%0, %%1\n ds_write_b32 %%0, %%1\n ds_write_b32 %%0, %%1\n"
                   "ds_write_b32 %%0, %%1\n ds_write_b32 %%0, %%1\n ds_write_b32 %%0, %%1\n ds_write_b32 %%0, %%1\n"
                   "s_waitcnt lgkmcnt(0)" :: "v"(a), "v"(it) : "memory");
    } else if (OP == 2) {
      unsigned long long r0,r1,r2,r3,r4,r5,r6,r7;
      asm volatile("ds_read_b64 %%0, %%8\n ds_read_b64 %%1, %%8\n ds_read_b64 %%2, %%8\n ds_read_b64 %%3, %%8\n"
                   "ds_read_b64 %%4, %%8\n ds_read_b64 %%5, %%8\n ds_read_b64 %%6, %%8\n ds_read_b64 %%7, %%8\n"
                   "s_waitcnt lgkmcnt(0)"
                   : "=v"(r0),"=v"(r1),"=v"(r2),"=v"(r3),"=v"(r4),"=v"(r5),"=v"(r6),"=v"(r7) : "v"(a) : "memory");
      acc2 += r0^r1^r2^r3^r4^r5^r6^r7;
    } else {
      unsigned long long v = it;
      asm volatile("ds_write_b64 %%0, %%1\n ds_write_b64 %%0, %%1\n ds_write_b64 %%0, %%1\n ds_write_b64 %%0, %%1\n"
                   "ds_write_b64 %%0, %%1\n ds_write_b64 %%0, %%1\n ds_write_b64 %%0, %%1\n ds_write_b64 %%0, %%1\n"
                   "s_waitcnt lgkmcnt(0)" :: "v"(a), "v"(v) : "memory");
    }
  }
  __syncthreads();
  out[blockIdx.x * blockDim.x + threadIdx.x] = acc + (unsigned)acc2 + smem[threadIdx.x];
}
void lds_bench(torch::Tensor out, int64_t op, int64_t pattern, int64_t blocks, int64_t threads) {
  auto s = at::hip::getCurrentHIPStream();
  unsigned* o = (unsigned*)out.data_ptr();
  int p = (int)pattern;
  if (op == 0) hipLaunchKernelGGL(k<0>, dim3(blocks), dim3(threads), 0, s, o, p);
  else if (op == 1) hipLaunchKernelGGL(k<1>, dim3(blocks), dim3(threads), 0, s, o, p);
  else if (op == 2) hipLaunchKernelGGL(k<2>, dim3(blocks), dim3(threads), 0, s, o, p);
  else hipLaunchKernelGGL(k<3>, dim3(blocks), dim3(threads), 0, s, o, p);
}
""" % ITER

_mod = None
def module():
    global _mod
    if _mod is None:
        tag = hashlib.sha1((CPP + HIP).encode()).hexdigest()[:12]
        build = os.path.join(tempfile.gettempdir(), f"kb_lds_bench_{tag}")
        os.makedirs(build, exist_ok=True)
        _mod = load_inline(name=f"kb_lds_bench_{tag}", cpp_sources=CPP, cuda_sources=HIP, functions=["lds_bench"],
                           build_directory=build, extra_cuda_cflags=["-O3", "--offload-arch=gfx950"], verbose=False)
    return _mod

def arm(op, pattern, blocks=256, threads=64):
    m = module()
    out = torch.empty(blocks * threads, dtype=torch.int32, device="cuda")
    o, p = OPS[op], PATTERNS[pattern]
    return lambda: m.lds_bench(out, o, p, blocks, threads)

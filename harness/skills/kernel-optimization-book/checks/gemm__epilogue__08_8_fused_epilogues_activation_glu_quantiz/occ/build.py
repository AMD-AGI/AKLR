"""Sleep kernels of 4 waves (256 threads) whose LDS and register footprint are set at compile time: static LDS of
`lds` bytes, and inline-asm clobbers of v<arch-1> and a<agpr-1> so the kernel descriptor reserves those registers.
A grid of 2 x 256 workgroups of a kernel that fits twice in a CU runs in one wave of slots; one that fits once in two."""
import os
import torch
from torch.utils.cpp_extension import load_inline

# label -> (LDS bytes, arch VGPRs, AGPRs)
VARIANTS = {
    "lds80k_v128_a128": (80 * 1024, 128, 128),
    "lds81k_v128_a128": (81 * 1024, 128, 128),
    "lds96k_v64_a0": (96 * 1024, 64, 0),
    "lds16k_v128_a128": (16 * 1024, 128, 128),
    "lds16k_v136_a128": (16 * 1024, 136, 128),
    "lds16k_v256_a0": (16 * 1024, 256, 0),
    "lds16k_v64_a192": (16 * 1024, 64, 192),
    "lds16k_v64_a200": (16 * 1024, 64, 200),
}


def _kernel(name, lds, v, a):
    clob = [f'"v{v - 1}"'] + ([f'"a{a - 1}"'] if a else [])
    return f"""
__global__ void __launch_bounds__(256) k_{name}(int iters, int* out) {{
  __shared__ int buf[{lds // 4}];
  buf[threadIdx.x * ({lds // 4} / 256)] = iters;
  __syncthreads();
  asm volatile("" ::: {", ".join(clob)});
  for (int i = 0; i < iters; ++i) __builtin_amdgcn_s_sleep(127);
  __syncthreads();
  if (buf[(threadIdx.x * 7) % {lds // 4}] == -12345) out[0] = 1;
}}
"""


def build():
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx950"
    src = "#include <hip/hip_runtime.h>\n#include <torch/extension.h>\n#include <ATen/hip/HIPContext.h>\n"
    src += "".join(_kernel(n, *p) for n, p in VARIANTS.items())
    src += "void launch(int which, int iters, int grid, torch::Tensor out) {\n  auto s = at::hip::getCurrentHIPStream();\n  switch (which) {\n"
    for i, n in enumerate(VARIANTS):
        src += f"  case {i}: hipLaunchKernelGGL(k_{n}, dim3(grid), dim3(256), 0, s, iters, out.data_ptr<int>()); break;\n"
    src += "  }\n}\n"
    mod = load_inline(name="kbocc_v1", cpp_sources="void launch(int which, int iters, int grid, torch::Tensor out);",
                      cuda_sources=src, functions=["launch"], extra_cuda_cflags=["-O3"],
                      verbose=False)
    return mod

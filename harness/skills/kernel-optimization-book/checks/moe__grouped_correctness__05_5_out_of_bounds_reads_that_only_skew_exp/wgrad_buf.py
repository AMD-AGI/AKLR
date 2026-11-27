"""Minimal grouped wgrad (dW_g = A_g^T-contraction over each group's tokens) with raw buffer descriptors."""
import os, torch
from torch.utils.cpp_extension import load_inline
_HERE = os.path.dirname(os.path.abspath(__file__))
_mod = None
def module():
    global _mod
    if _mod is None:
        os.environ["PYTORCH_ROCM_ARCH"] = "gfx950"
        src = open(os.path.join(_HERE, "wgrad_buf.hip")).read()
        _mod = load_inline("kbc_wgrad_buf", cpp_sources="torch::Tensor run(torch::Tensor A, torch::Tensor B, torch::Tensor offs, torch::Tensor nrec, int64_t OUT, int64_t IN, int64_t Mt, int64_t mode);", cuda_sources=src, functions=["run"],
                           extra_cuda_cflags=["-O3"], verbose=False)
    return _mod

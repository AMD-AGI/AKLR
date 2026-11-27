"""aiter's FlyDSL split-K HGEMM (the builder carried by the delivered gemm_n3584_k512 kernel) at a chosen SPLIT_K:
split 0 zeroes C (or writes the bias into it), signals, and every split then adds its fp32 partial, rounded to bf16,
into C with packed bf16 atomic fadd (vec2) in arrival order. ``make(split, ...)`` gives a ``run`` of the gemm op."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .splitk_hgemm import compile_hgemm_kernel
from .tensor_shim import _run_compiled, ptr_arg


def _config(m):
    if m <= 16:
        return dict(TILE_M=16, TILE_N=32, TILE_K=256, BLOCK_M_WARPS=1, BLOCK_N_WARPS=1)
    if m <= 64:
        return dict(TILE_M=32, TILE_N=32, TILE_K=256, BLOCK_M_WARPS=1, BLOCK_N_WARPS=2)
    return dict(TILE_M=32, TILE_N=64, TILE_K=128, BLOCK_M_WARPS=1, BLOCK_N_WARPS=4, STAGES=3, B_TO_LDS=True)


_FLAGS = {}


def _flags(device, size=1 << 16):
    if device not in _FLAGS:
        _FLAGS[device] = (torch.zeros(size, dtype=torch.int32, device=device),
                          torch.zeros(size, dtype=torch.int32, device=device))
    return _FLAGS[device]


@functools.cache
def _launch_for(m, n, k, split, has_bias):
    kernel = compile_hgemm_kernel("bf16", n, k, SPLIT_K=split, HAS_BIAS=has_bias, **_config(m))

    def launch(a, b, out, bias=None):
        stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
        sem, sig = _flags(a.device)
        null = flyc.from_c_void_p(fx.Uint8, 0)
        _run_compiled(kernel, ptr_arg(out), ptr_arg(a), ptr_arg(b), ptr_arg(bias) if has_bias else null, m,
                      ptr_arg(sem) if split > 1 else null, ptr_arg(sig) if split > 1 else null, stream)

    return launch


def make(split, has_bias=False):
    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out):
        _launch_for(a.shape[0], b.shape[0], a.shape[1], split, has_bias)(a, b, out, bias)
    return run

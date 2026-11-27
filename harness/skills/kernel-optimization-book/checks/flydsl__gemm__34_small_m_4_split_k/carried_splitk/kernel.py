"""aiter's FlyDSL HGEMM builder at dbd8bf5bd (``splitk_hgemm.py``, carried by the delivered gemm_n3584_k512 kernel
243648f4674e3d98) with its split-K knob exposed: ``make(**config)`` compiles one configuration (raising when the
builder refuses it) and returns a ``run`` for AKLR's gemm call. The semaphore and signal counters are the 256-entry
zeroed buffers aiter's gemm_kernels.py allocates; the kernel resets them itself after each split-K group."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .splitk_hgemm import SPLIT_K_SEMAPHORE_MAX_LEN, compile_hgemm_kernel
from .tensor_shim import _run_compiled, ptr_arg

_COUNTERS = {}


def _counters(device):
    if device not in _COUNTERS:
        _COUNTERS[device] = tuple(
            torch.zeros((SPLIT_K_SEMAPHORE_MAX_LEN,), dtype=torch.int32, device=device) for _ in range(2))
    return _COUNTERS[device]


def compile_only(n, k, **config):
    return compile_hgemm_kernel("bf16", n, k, **config)


def make(**config):
    @functools.cache
    def launch_for(m, n, k):
        kernel = compile_hgemm_kernel("bf16", n, k, **config)

        def launch(a, b, out):
            semaphore, signal = _counters(a.device)
            stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
            null = flyc.from_c_void_p(fx.Uint8, 0)
            _run_compiled(kernel, ptr_arg(out), ptr_arg(a), ptr_arg(b), null, m, ptr_arg(semaphore),
                          ptr_arg(signal), stream)

        return launch

    def run(*, a, b, trans_b, bias, out_dtype, out):
        launch_for(a.shape[0], b.shape[0], a.shape[1])(a, b, out)

    return run


run = make(TILE_M=16, TILE_N=32, TILE_K=256, BLOCK_M_WARPS=1, BLOCK_N_WARPS=1)

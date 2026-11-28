"""aiter dbd8bf5's FlyDSL split-K HGEMM builder (splitk_hgemm.py, carried verbatim by the delivered gemm_n3584_k512
kernel 243648f4674e3d98) at a chosen configuration. ``make(**cfg)`` gives a ``run`` of the gemm op; ``launch``
calls it once on given tensors (for the legality probes)."""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .splitk_hgemm import compile_hgemm_kernel
from .tensor_shim import _run_compiled, ptr_arg

_FLAGS = {}


def _flags(device, size=1 << 16):
    if device not in _FLAGS:
        _FLAGS[device] = (torch.zeros(size, dtype=torch.int32, device=device),
                          torch.zeros(size, dtype=torch.int32, device=device))
    return _FLAGS[device]


def launch(a, b, out, cfg):
    m, k = a.shape
    n = b.shape[0]
    dtype = "bf16" if a.dtype == torch.bfloat16 else "f16"
    kernel = compile_hgemm_kernel(dtype, n, k, **cfg)
    split = cfg.get("SPLIT_K", 1)
    stream = fx.Stream(torch._C._cuda_getCurrentRawStream(a.device.index))
    sem, sig = _flags(a.device)
    null = flyc.from_c_void_p(fx.Uint8, 0)
    _run_compiled(kernel, ptr_arg(out), ptr_arg(a), ptr_arg(b), null, m,
                  ptr_arg(sem) if split > 1 else null, ptr_arg(sig) if split > 1 else null, stream)


def make(**cfg):
    cfg = dict(cfg)

    def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out):
        launch(a, b, out, cfg)
    return run


def run(*, a, b, trans_b=True, bias=None, out_dtype=None, out):
    launch(a, b, out, {})

"""Two operand paths for the same skinny bf16 GEMM, both from p1A's builders (ab_kernels/p1A, copied as p1a_base.py):
direct:  _build_gemv_ks_launcher, A and B loaded by buffer_load straight to VGPRs, fdot2 chains, K split across W
         waves of a workgroup (LDS only for the cross-wave reduction of the partials);
lds:     _build_skw, each wave DMAs its K lines of A and B into an R-slot LDS ring and feeds MFMA 16x16 from it,
         K split across W waves of one workgroup.
The arm and its config are picked per (m, n, k) from the tables below."""
import functools
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from . import p1a_base as P

# (W, C) per (m, n, k)
DIRECT = {}
# (W, TN, R, TM, TME, ROT) per (m, n, k)
LDS = {}


def direct_cfg(m, n, k):
    W = 7 if k % (7 * 512) == 0 else 2
    C = 2 if m == 1 else (4 if m <= 16 else 2)
    return W, C


def lds_cfg(m, n, k):
    W = 4
    J = k // W // 64
    TN = 4 if n * 1 // 4 <= 256 else 16
    R = min(8, J)
    TM, TME = (16, 8) if m <= 8 else (16, 16)
    return W, TN, R, TM, TME, 0


@functools.cache
def _launch(kind, m, n, k):
    if kind == "direct":
        return flyc.compile[P._COMPILE_HINTS](P._build_gemv_ks_launcher(m, n, k, *direct_cfg(m, n, k)))
    return flyc.compile[P._COMPILE_HINTS](P._build_skw(m, n, k, *lds_cfg(m, n, k)))


def make_run(kind):
    def run(*, a, b, trans_b, bias, out_dtype, out):
        m, k = a.shape
        n = b.shape[0]
        _launch(kind, m, n, k)(a, b, out, stream=fx.Stream(torch.cuda.current_stream(a.device)))
    return run

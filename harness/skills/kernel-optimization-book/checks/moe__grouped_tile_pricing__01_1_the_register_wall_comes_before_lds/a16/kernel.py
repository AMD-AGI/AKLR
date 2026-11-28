"""aiter's FlyDSL bf16 GEMM (gemm_a16w16_gfx950, 'A16') at a chosen tile and wave grid: the arms of check_1.

make(**cfg) returns a run(*, a, b, trans_b, bias, out_dtype, out) for AKLR's gemm task; cfg goes to the kernel
builder's user_kwargs (block_m, block_n, block_k, m_waves, n_waves, use_half_tile_interleaved, ...)."""
import torch
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import gemm_a16w16


def make(**cfg):
    def run(*, a, b, trans_b, bias, out_dtype, out, **_):
        assert trans_b and bias is None
        gemm_a16w16(a, b.t(), out=out, user_kwargs=dict(cfg), layout="nt")
        return out
    return run

"""aiter's FlyDSL gfx950 hgemm (kernels/gemm_a16w16_gfx950.py) at a fixed 128x128x64 tile, 2 LDS stages, 8 waves
(2 along M, 4 along N), plain (not half-tile-interleaved) body, one tile per workgroup, no split-K.
_LDS_PAD = 0: the kernel's own 64 KiB of (static) LDS, so two workgroups fit a CU's 160 KiB.
_LDS_PAD > 0: the launch adds that many bytes of dynamic LDS on top of the static 64 KiB (measured: +16 KiB still
runs two per CU, +17 KiB one per CU); the code object is otherwise the same."""

import flydsl.compiler.kernel_function as _kf
from aiter.ops.flydsl.kernels import gemm_a16w16_gfx950 as _g

_LDS_PAD = 17 * 1024
_KW = dict(block_m=128, block_n=128, block_k=64, stages=2, split_k=1, m_waves=2, n_waves=4, k_waves=1,
           group_m=0, use_half_tile_interleaved=False)
_cache = {}  # this arm's compiled dispatchers, kept apart from the other arm's


def _launch_padded(self, *args, **kwargs):
    kwargs["smem"] = _LDS_PAD
    return _orig_launch(self, *args, **kwargs)


_orig_launch = _kf.KernelLauncher.launch


def run(*, a, b, trans_b, bias, out_dtype, out):
    if not trans_b or bias is not None:
        raise ValueError("expects trans_b=True and no bias")
    jit = _g.gemm_a16w16_gfx950
    saved = getattr(jit, "_compiled_cache", None)
    jit._compiled_cache = _cache
    if _LDS_PAD:
        _kf.KernelLauncher.launch = _launch_padded
    try:
        _g.gemm_a16w16(a, b.t(), out=out, user_kwargs=dict(_KW), layout="nt", out_dtype=out.dtype)
    finally:
        _kf.KernelLauncher.launch = _orig_launch
        jit._compiled_cache = saved

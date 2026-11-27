"""Arms of the p3A FlyDSL bf16 GEMM (kernel.py, copied from /shared/ab_kernels/p3A with one knob added, NOCARRY) on one tile body:
256x256 tile, four waves (2x2), XCD-major grouped order, two-stage LDS ring, one barrier per 64-wide K step.

    one_tile   ONE_TILE=True: grid = tiles, one tile per workgroup
    walk       ONE_TILE=False: when the tiles are whole 256-CU rounds, a persistent grid of 256 walks tiles b, b + 256,
               ...; the next tile's two ring stages are loaded under this tile's epilogue (kernel.py: `nxt`)
    walk_xfer  the walk with XFER=1: the next tile's entry wait counts the previous tile's C stores, so it waits for
               stage 0 only, not their acks (no workgroup-wide wait on the stores between tiles)
"""
import functools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel as p3a  # noqa: E402

import flydsl.expr as fx  # noqa: E402

BASE = dict(BM=256, BN=256, GROUP_N=4, ROW_GROUPS=True, C_AUX=16)
ARMS = {"one_tile": dict(ONE_TILE=True), "walk": dict(ONE_TILE=False), "walk_xfer": dict(ONE_TILE=False, XFER=1),
        "walk_nocarry": dict(ONE_TILE=False, NOCARRY=1)}


@functools.cache
def _plan(arm, m, n, k):
    return p3a.compiled(m, n, k, **BASE, **ARMS[arm])


def make_run(arm):
    def run(*, a, b, trans_b, bias, out_dtype, out):
        assert trans_b and bias is None
        fn, ws_numel = _plan(arm, a.shape[0], b.shape[0], a.shape[1])
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
        fn(a, b, out, ws, fx.Stream(torch.cuda.current_stream(a.device)))
        return out
    return run

"""Arms of the p3A FlyDSL bf16 GEMM (kernel.py, an unchanged copy of /shared/ab_kernels/p3A/kernel.py) on one tile
body: 256x256 tile, four waves, two-stage LDS ring, and a persistent grid of 256 workgroups that walks tiles b, b + 256,
... (taken when the tiles are whole 256-CU rounds). Between two tiles a wave issues, in this order: the next tile's
stage-0 DMAs (under the last K steps), this tile's C stores, the next tile's stage-1 DMAs; the next tile's first
step then waits with one vmcnt for stage 0.

    walk        entry wait vmcnt(stage-1 DMAs): on gfx950's one counter it also waits for every C store's ack
    walk_xfer   XFER=1: entry wait vmcnt(stage-1 DMAs + C stores), so only stage 0 is waited for and the C stores stay
                in flight under the next tile's first steps (the first tile issues as many dropped out-of-range stores
                so the count holds)
"""
import functools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel as p3a  # noqa: E402

import flydsl.expr as fx  # noqa: E402

BASE = dict(BM=256, BN=256, GROUP_N=4, ROW_GROUPS=True, C_AUX=16, ONE_TILE=False)
ARMS = {"walk": dict(), "walk_xfer": dict(XFER=1)}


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

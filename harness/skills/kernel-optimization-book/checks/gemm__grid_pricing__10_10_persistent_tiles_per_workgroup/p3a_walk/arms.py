"""Arms of the p3A FlyDSL bf16 GEMM (kernel.py, copied from /shared/ab_kernels/p3A with one knob added, NOCARRY; its
STAGGER knob is p3A's own) on one tile body: 256x256 tile, four waves (2x2), grouped row order, two-stage LDS ring.

    one_tile   ONE_TILE=True: grid = tiles, one tile per workgroup, no next-tile loads anywhere
    walk       ONE_TILE=False: when the tiles are whole 256-CU rounds, a persistent grid of 256 walks tiles b, b + 256,
               ...; the next tile's stage 0 is loaded under this tile's last K blocks and stage 1 after its epilogue
               (kernel.py: `nxt`). At exactly one round the body is the same and those loads are issued masked.
    walk_nocarry  the walk with both next-tile stages loaded after the epilogue
    stagger<S>    the walk with STAGGER=S, STAG_MODE=0: workgroups with (pid // 8) odd in the first round run
                  `s_sleep` for S units in total (one unit = 64 clocks) before their first fill
"""
import functools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel as p3a  # noqa: E402

import flydsl.expr as fx  # noqa: E402

BASE = dict(BM=256, BN=256, ROW_GROUPS=True, C_AUX=16)


def arm_opts(arm):
    if arm == "one_tile":
        return dict(ONE_TILE=True)
    if arm == "walk":
        return dict(ONE_TILE=False)
    if arm == "walk_nocarry":
        return dict(ONE_TILE=False, NOCARRY=1)
    if arm.startswith("stagger"):
        return dict(ONE_TILE=False, STAGGER=int(arm[len("stagger"):]), STAG_MODE=0)
    raise KeyError(arm)


@functools.cache
def _plan(arm, m, n, k):
    group_n = 4 if (m // 256) % 4 == 0 else 2
    return p3a.compiled(m, n, k, GROUP_N=group_n, **BASE, **arm_opts(arm))


def make_run(arm):
    def run(*, a, b, trans_b, bias, out_dtype, out):
        assert trans_b and bias is None
        fn, ws_numel = _plan(arm, a.shape[0], b.shape[0], a.shape[1])
        ws = torch.empty((ws_numel,), dtype=torch.float32, device=a.device) if ws_numel else out
        fn(a, b, out, ws, fx.Stream(torch.cuda.current_stream(a.device)))
        return out
    return run

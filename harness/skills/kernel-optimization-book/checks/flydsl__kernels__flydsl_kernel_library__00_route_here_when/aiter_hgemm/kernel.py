"""aiter's own FlyDSL bf16 HGEMM (aiter.ops.flydsl.gemm_kernels.flydsl_hgemm), called directly: what an author
gets by reusing aiter's kernel instead of writing one. The config is the gfx950 libtype=flydsl row of aiter's
bf16 tuned tables for this (n, k) at the nearest m not above this m (any m above when none is below); with no
row for this (n, k), a fixed tile (16x32x128 at m <= 32, the entry's default 128x128x64 above), no split-K."""

import functools
import glob
import os

import aiter
import torch
from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm, get_flydsl_hgemm_kernel_params

_KEYS = ("block_m", "block_n", "block_k", "stages", "split_k", "m_waves", "n_waves", "k_waves", "group_m",
         "k_stagger", "b_non_temporal", "policy")


@functools.lru_cache(maxsize=None)
def _rows(n, k):
    root = os.path.join(os.path.dirname(aiter.__file__), "configs")
    rows = {}
    for path in [os.path.join(root, "bf16_tuned_gemm.csv")] + glob.glob(os.path.join(root, "model_configs", "*bf16_tuned_gemm.csv")):
        for line in open(path):
            f = line.strip().split(",")
            if len(f) < 15 or f[0] != "gfx950" or f[1] != "256" or f[10] != "flydsl":
                continue
            if f[3] != str(n) or f[4] != str(k) or f[5] != "False" or f[7] != "torch.bfloat16":
                continue
            p = get_flydsl_hgemm_kernel_params(f[14])
            if p is not None and p.get("target_gfx") == "gfx950" and not p.get("use_half_tile_interleaved"):
                rows.setdefault(int(f[2]), {key: p[key] for key in _KEYS})
    return rows


@functools.lru_cache(maxsize=None)
def config(m, n, k):
    rows = _rows(n, k)
    if rows:
        below = [r for r in rows if r <= m]
        return rows[max(below)] if below else rows[min(rows)]
    if m <= 32:
        return dict(block_m=16, block_n=32, block_k=128, stages=6, m_waves=1, n_waves=2, k_waves=1, group_m=0)
    return dict(block_m=128, block_n=128, block_k=64, stages=2, m_waves=2, n_waves=2, k_waves=1, group_m=0)


def run(*, a, b, trans_b, bias, out_dtype, out):
    if trans_b and bias is None and a.dtype == torch.bfloat16 and out.dtype == a.dtype:
        flydsl_hgemm(a, b, out=out, **config(a.shape[0], b.shape[0], a.shape[1]))
        return
    torch.matmul(a, b.t() if trans_b else b, out=out)

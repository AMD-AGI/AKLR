# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Joint config sweep planning — the pure core of the parallel-fan-out accelerator.

This solves two problems:

1. **Joint optima.** Greedy one-variable-at-a-time tuning misses coupled optima — the split-K
   optimum MOVES with the reduce-grid width. So the sweep must be over the *product* of the
   coupled axes, not one axis at a time.

2. **Idle hardware.** The loop benches one candidate at a time on one GPU while the other 7
   sit at 0%. A config sweep is embarrassingly parallel, so we plan a batch and fan it out.

Everything here is pure (candidate generation, occupancy pre-filter, winner selection) so it
unit-tests without a GPU; the concurrent benching + dynamic GPU dispatch is the executor's seam
(``mcp_server/tools/sweep.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from math import ceil


@dataclass(frozen=True)
class SweepSpec:
    """A joint sweep over coupled parameter axes. ``axes`` maps a config key to its candidate
    values; ``generate`` yields the full Cartesian product (every combination), because the
    axes interact and cannot be optimized independently."""

    axes: dict[str, list] = field(default_factory=dict)

    def generate(self) -> list[dict]:
        if not self.axes:
            return []
        keys = list(self.axes)
        return [dict(zip(keys, combo)) for combo in product(*(self.axes[k] for k in keys))]


def matmul_workgroups(cfg: dict, M: int, N: int, *,
                      bm_key: str = "BLOCK_M", bn_key: str = "BLOCK_N",
                      splitk_key: str = "SPLIT_K", default_bm: int = 32) -> int | None:
    """Analytic launched-workgroup count for a split-K GEMM candidate:
    ``cdiv(M,BLOCK_M) * cdiv(N,BLOCK_N) * SPLIT_K``. Returns None if BLOCK_N is missing/invalid
    (can't estimate). This is the occupancy signal used to prune before spending a bench."""
    bn = cfg.get(bn_key)
    if not isinstance(bn, int) or bn <= 0 or M <= 0 or N <= 0:
        return None
    bm = cfg.get(bm_key, default_bm)
    if not isinstance(bm, int) or bm <= 0:
        bm = default_bm
    sk = cfg.get(splitk_key, 1)
    if not isinstance(sk, int) or sk <= 0:
        sk = 1
    return ceil(M / bm) * ceil(N / bn) * sk


def prune_by_occupancy(candidates: list[dict], M: int, N: int, cu_count: int, *,
                       min_occ: float = 0.5, **wg_kwargs) -> tuple[list[dict], list[dict]]:
    """Split candidates into (kept, pruned): drop those whose analytic matmul workgroup count
    is below ``min_occ * cu_count`` — provably launch-starved, not worth a ~19 s bench. A
    candidate whose workgroups can't be estimated is KEPT (fail-open: never prune blind).

    Returns (kept, pruned) so the caller can log exactly what was dropped (no silent caps)."""
    threshold = min_occ * cu_count
    kept, pruned = [], []
    for c in candidates:
        wg = matmul_workgroups(c, M, N, **wg_kwargs)
        (kept if (wg is None or wg >= threshold) else pruned).append(c)
    return kept, pruned


def best_result(results: list[dict], *, ms_key: str = "wall_ms",
                correct_key: str = "correct") -> dict | None:
    """Pick the fastest CORRECT result from a benched batch. Ignores entries that are
    incorrect, missing a time, or non-positive. Returns None if none qualify."""
    valid = [r for r in results
             if r.get(correct_key, True) and isinstance(r.get(ms_key), (int, float))
             and r[ms_key] > 0]
    return min(valid, key=lambda r: r[ms_key]) if valid else None


# The canonical joint sweep for the DSR1 skinny-M split-K + reduce-kernel structure: these
# coupled axes matter together (split-K fan-out × reduce-grid width × N-tile).
def splitk_reduce_spec(split_k=(1, 2, 3, 4, 5, 6, 8),
                       reduce_block=(32, 64, 128),
                       block_n=(16, 32, 64)) -> SweepSpec:
    return SweepSpec(axes={"SPLIT_K": list(split_k),
                           "REDUCE_BLOCK": list(reduce_block),
                           "BLOCK_N": list(block_n)})

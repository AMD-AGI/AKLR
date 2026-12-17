# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's fused all-reduce and sublayer boundary on steps of more than 16384 rows, a route with no op behind it.

Ergo's AMD path (vLLM's ``models/ergo/amd``, routes ``ergo_boundary_attn`` / ``ergo_boundary_ffn``) ends each sublayer
in ``AllReduceBoundary``: the TP all-reduce of the branch's partial (and of the shared expert's, after an MoE layer) and
the boundary after it (the post norm, the gated residual, the next input's norm) as one amd_kernels launch,
``ErgoBoundaryComm.allreduce_residual_norm``. vLLM serves a step of up to 16384 rows that way, where the entry's
measured row tables end (``akr_glue.MAX_ROWS``); a longer one (a prefill step, up to ``--max-num-batched-tokens``)
runs RCCL's all-reduce of each partial and then vLLM's Triton boundary.

The kernel itself takes up to 32768 rows (its ``host.MAX_ROWS``) and reduces and normalizes each row alike whatever the
row count, so the route runs a longer step as one fused launch on the step's communicator, and a step past 32768 rows as
equal blocks of at most that, into the step's outputs. It takes a step where the entry takes the step's first 16384 rows
(``allreduce_residual_norm_blocker``: the rank count, dtypes, devices and layouts it serves); a step of up to 16384 rows,
and one the entry declines, is vLLM's. Every rank holds the step's rows, so every rank makes the same launches.

On 8 x MI355X (TP8, max over ranks) the launch takes 4.32 ms at 32768 rows with the shared expert against 6.18 ms for
RCCL's all-reduces and the Triton boundary, 2.94 against 3.37 ms without; its rows match blocks of 16384 bit for bit
and are nearer amd_kernels' fp64 reference than vLLM's (whose RCCL sums in bf16). Served (the daily recipe, AKLR's
other routes off), a 28.4k-row prefill step of four ~7100-token prompts takes 0.77 s against 0.865.
``AKLR_DISABLE=ergo_boundary_rows@1.0`` turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["BLOCK_ROWS", "ROUTE_ID", "SERVED_ROWS", "blocks"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_boundary_rows@1.0"
# the longest step vLLM serves with the fused boundary: the entry's row tables end there
SERVED_ROWS = 16384
# the most rows one launch takes (the kernel's host.MAX_ROWS)
BLOCK_ROWS = 32768

_BOUNDARY = "vllm.models.ergo.amd.ops.norm.AllReduceBoundary.__call__"
_COMM = "amd_kernels.norm.allreduce_ergo_residual_rmsnorm_h8192_ranks8.host.ErgoBoundaryComm"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"


def blocks(rows: int) -> list[slice]:
    """A step's rows as equal blocks of at most BLOCK_ROWS, in order."""
    count = -(-rows // BLOCK_ROWS)
    size = -(-rows // count)
    return [slice(start, min(start + size, rows)) for start in range(0, rows, size)]


def _longer(rows: int) -> bool:
    return rows > SERVED_ROWS and ROUTE_ID not in env.disabled_contracts()


@vllm_route(_BOUNDARY, "vllm.models.ergo.amd.ops.norm.step_rows", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID)
def _step_rows(m, shared=True):
    """A step past SERVED_ROWS goes on to the entry's verdict (``_blocker``) instead of vLLM's all-reduces."""
    return True if _longer(m) else FallbackReason.OUT_OF_CONTRACT


@vllm_route(
    _BOUNDARY, "amd_kernels.norm.allreduce_residual_norm_blocker", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID
)
def _blocker(comm, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps, shared=None,
             shared_scale=None, residual_out=None, next_input=None):  # fmt: skip
    """The entry's verdict on the first SERVED_ROWS rows of a longer step whose row tensors all hold its rows."""
    rows = partial.shape[0] if partial.ndim == 2 else 0
    by_row = (residual, shared, residual_out, next_input)
    if not _longer(rows) or any(t is not None and (t.ndim != 2 or t.shape[0] != rows) for t in by_row):
        return FallbackReason.OUT_OF_CONTRACT
    first = slice(0, SERVED_ROWS)
    head = [None if t is None else t[first] for t in by_row]
    return original(_blocker)(comm, partial[first], head[0], post_weight, branch_coef, residual_coef, next_weight, eps,
                              head[1], shared_scale, head[2], head[3])  # fmt: skip


@vllm_route(_BOUNDARY, f"{_COMM}.allreduce_residual_norm", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID)
def _allreduce_residual_norm(self, partial, residual, post_weight, branch_coef, residual_coef, next_weight, eps,
                             shared=None, shared_scale=None, residual_out=None, next_input=None):  # fmt: skip
    """A step past SERVED_ROWS in blocks of at most BLOCK_ROWS: (residual_out, next_input), into those given."""
    if partial.ndim != 2 or not _longer(partial.shape[0]):
        return FallbackReason.OUT_OF_CONTRACT
    if residual_out is None:
        residual_out = torch.empty_like(residual)
    if next_input is None:
        next_input = torch.empty_like(partial)
    launch = original(_allreduce_residual_norm)
    for block in blocks(partial.shape[0]):
        launch(self, partial[block], residual[block], post_weight, branch_coef, residual_coef, next_weight, eps,
               None if shared is None else shared[block], shared_scale, residual_out[block], next_input[block])  # fmt: skip
    return residual_out, next_input

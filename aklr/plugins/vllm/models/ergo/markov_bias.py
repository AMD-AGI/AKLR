# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The FP32 DSpark Markov chain's bias as a Triton GEMV, a route with no op behind it.

Ergo's FP32 draft head runs the Markov steps on each rank's vocabulary shard (vLLM's
``akr_markov_fp32.Fp32ShardedMarkov``). Each of its six steps (``_steps``) first takes its bias,
``torch.mm(embed, w2_shard.t(), out_dtype=torch.float32)``: the requests' embedding of the token sampled last
([n, 256] bf16, the leading rows of the chain's ``embed`` buffer, which the step's combine kernel rewrites) times this
rank's [32768, 256] bf16 shard of ``markov_w2``, 16.8 MB read for a few rows, serially on the draft step's critical
path. hipBLASLt takes 6.5 to 6.7 us for it at 1 to 16 requests and 8.3 at 48 on one MI355X (cold weights, in a CUDA
graph); the route hands ``_steps`` a bias that runs one Triton launch instead, a program a block of 64 output
columns, the requests' rows in one 16- or 64-row tile, the 256 products of each output summed in float32: 4.7 to
5.0 us, and 6.7 at 48 requests. The products are the same; their sum's order is the GEMV's, so a logit can differ
from hipBLASLt's in its last bits (2e-7 of the largest at most, measured).

The chain's other kernels, its cross-step protocol and its warm-up (which compiles alone) are vLLM's; more requests
than MAX_ROWS, a weight or embedding other than the measured bf16 [*, 256] ones, and ``warm`` calls stay vLLM's.
``AKLR_DISABLE=ergo_markov_bias_gemv@1.0`` turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["MAX_ROWS", "ROUTE_ID", "gemv"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_markov_bias_gemv@1.0"
_MARKOV = "vllm.models.ergo.amd.akr_markov_fp32.Fp32ShardedMarkov"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# the most requests measured (the daily recipe's concurrency 48)
MAX_ROWS = 48
# markov_rank: the reduction length the kernel takes whole
_RANK = 256
_BLOCK_N = 64


@triton.jit
def _gemv_kernel(
    x_ptr, w_ptr, out_ptr, n_rows, n_cols, K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rows = tl.arange(0, BLOCK_M)
    ks = tl.arange(0, K)
    x = tl.load(x_ptr + rows[:, None] * K + ks[None, :], mask=rows[:, None] < n_rows, other=0.0)
    w = tl.load(w_ptr + cols[:, None] * K + ks[None, :], mask=cols[:, None] < n_cols, other=0.0)
    acc = tl.dot(x, tl.trans(w))
    mask = (rows[:, None] < n_rows) & (cols[None, :] < n_cols)
    tl.store(out_ptr + rows[:, None] * n_cols + cols[None, :], acc, mask=mask)


def gemv(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x @ w.t() into float32, x [n, 256] and w [N, 256] bf16, both row-major."""
    out = torch.empty(x.shape[0], w.shape[0], dtype=torch.float32, device=x.device)
    block_m = 16 if x.shape[0] <= 16 else 64
    _gemv_kernel[(triton.cdiv(w.shape[0], _BLOCK_N),)](
        x, w, out, x.shape[0], w.shape[0], K=_RANK, BLOCK_M=block_m, BLOCK_N=_BLOCK_N
    )
    return out


@vllm_route(f"{_MARKOV}.__call__", f"{_MARKOV}._steps", versions=(_ERGO_NIGHTLY,))
def _steps(self, num_reqs, base, bias_fn, idx_map, sample_pos, warm):
    """vLLM's chain with each step's bias from the GEMV on the requests' rows of ``embed``."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    if warm or not 0 < num_reqs <= MAX_ROWS:
        return FallbackReason.NO_WORKLOAD
    w, embed = self.w2_shard, self.embed
    # the head's dtype and rank as the checkpoint has them; the shard (a row slice of the weight) and the buffer are
    # row-major on the GPU as the chain makes them
    if w.dtype != torch.bfloat16 or embed.dtype != torch.bfloat16 or w.shape[1] != _RANK:
        return FallbackReason.OUT_OF_CONTRACT
    rows = embed[:num_reqs]
    original(_steps)(self, num_reqs, base, lambda i: gemv(rows, w), idx_map, sample_pos, warm)
    return None

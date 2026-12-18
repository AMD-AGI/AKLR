# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A verify step's drafted and verified draft tokens per request in one launch, a route with no op behind it.

After sampling, vLLM's ``GPUModelRunner._get_num_drafted_and_verified`` counts each request's drafted tokens (its
draft slots not -1) and the verified ones (the logits rows the forward had for it less the bonus token, at most the
drafted), for the spec-decode statistics: seven eager launches on the main stream, an index, a compare, a cast, a
sum, a diff, a subtraction and a minimum, about 1.6 us each at Ergo's concurrency 1. The route computes both counts
in one Triton launch, a program a request: the same integers, in the same dtypes (int64), vLLM's indexing of the
draft slots by ``idx_mapping`` included (a -1 picks the last slot, as torch's indexing does). A step without a
speculator or without draft tokens is vLLM's own, which returns no counts.
``AKLR_DISABLE=ergo_spec_counts@1.0`` turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_spec_counts@1.0"
_RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"


@vllm_route(f"{_RUNNER}.sample_tokens", f"{_RUNNER}._get_num_drafted_and_verified", versions=(_ERGO_NIGHTLY,))
def _get_num_drafted_and_verified(self, input_batch):
    """vLLM's two counts of a verify step, ``(num_drafted, num_verified)``, from one launch."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    if self.speculator is None or input_batch.num_draft_tokens_per_req is None:
        return FallbackReason.OUT_OF_CONTRACT
    draft = self.req_states.draft_tokens
    idx, cu = input_batch.idx_mapping, input_batch.cu_num_logits
    n = idx.shape[0]
    if (
        not draft.is_cuda
        or draft.dtype != torch.int64
        or draft.dim() != 2
        or draft.stride(1) != 1
        or idx.dtype != torch.int64
        or idx.dim() != 1
        or cu.dtype not in (torch.int32, torch.int64)
        or cu.dim() != 1
        or cu.shape[0] != n + 1
        or not idx.is_contiguous()
        or not cu.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    drafted = torch.empty(n, dtype=torch.int64, device=draft.device)
    verified = torch.empty(n, dtype=torch.int64, device=draft.device)
    if n:
        _counts_kernel[(n,)](
            draft,
            draft.stride(0),
            draft.shape[0],
            idx,
            cu,
            self.model_state.num_new_sampled_tokens_per_step,
            drafted,
            verified,
            N_SPEC=draft.shape[1],
            BLOCK=triton.next_power_of_2(max(draft.shape[1], 1)),
        )
    return drafted, verified


@triton.jit
def _counts_kernel(
    draft_ptr,
    draft_stride,
    n_slots,
    idx_ptr,
    cu_ptr,
    n_bonus,
    drafted_ptr,
    verified_ptr,
    N_SPEC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    slot = tl.load(idx_ptr + req)
    # torch's indexing: a negative index counts from the end
    slot = tl.where(slot < 0, slot + n_slots, slot)
    cols = tl.arange(0, BLOCK)
    tokens = tl.load(draft_ptr + slot * draft_stride + cols, mask=cols < N_SPEC, other=-1)
    drafted = tl.sum((tokens != -1).to(tl.int64), axis=0)
    in_forward = (tl.load(cu_ptr + req + 1) - tl.load(cu_ptr + req) - n_bonus).to(tl.int64)
    tl.store(drafted_ptr + req, drafted)
    tl.store(verified_ptr + req, tl.minimum(in_forward, drafted))

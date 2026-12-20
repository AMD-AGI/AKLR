# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's aux hidden states written once a decode step, where vLLM writes them three times; routes with no op behind
them.

Ergo's AMD path (vLLM's ``models/ergo/amd``, route ``ergo_aux_staging``) writes the five aux hidden states DSpark
drafts from into column slices of one buffer, ``ErgoModel.aux_staging`` ([max_num_batched_tokens, 5 x 8192] bf16), as
its layers run. vLLM then copies them twice more on a FULL-graph decode step:

- ``ModelCudaGraphManager.capture``'s ``store_capture_output`` records five copies into the graph, each aux into a
  persistent buffer of its own (20.6 us a step in the c1 trace, five launches);
- the speculator's ``_store_hidden_states`` concatenates them into its ``_aux_staging``, the rows its FULL graph reads
  (one launch, eager).

Before the capture, the routes make both destinations the model's buffer itself: the graph manager's persistent aux
buffers its column slices, and the speculator's ``_aux_staging`` its leading rows (same width, dtype and row-major
layout). Each of vLLM's copies then has the same memory on both sides: PyTorch's ``copy_`` returns at once on views of
the same data (nothing is recorded), and ``_store_hidden_states`` leaves out the concatenation, which would be a copy
onto itself (``torch.cat`` refuses an output its inputs overlap). The draft reads the same rows the target wrote, in the
same step, before the next step's forward writes them again (one stream). The buffer is zeroed once at the capture, so
rows no forward wrote yet (padding rows of the draft's graph) hold zeros, as the speculator's own buffer did.

Dual-batch overlap (the nightly recipe's ``--enable-dbo``) leaves this as it is. A step it splits runs each micro-batch
on the rows of the step from its token offset, and Ergo's model writes that micro-batch's aux at the same rows of the
buffer (``dbo_current_ubatch_token_offset``); vLLM's ``merge_ubatch_outputs`` returns adjacent row ranges of one buffer
as the view spanning them, so the step's aux are the buffer's rows from 0 as without the split. A step it does not split
(every decode step under the recipe's decode threshold of 65536 tokens) runs no micro-batch at all.

The routes take a runner whose model stages its aux hidden states this way, whose speculator stages the FULL graph's
rows, and whose model's buffer is at least as wide in rows as both destinations. Any other runner keeps vLLM's buffers
and copies. A step whose aux are not the staged rows in place (a model that wrote them elsewhere, micro-batches vLLM
concatenated) has vLLM's concatenation. ``AKLR_DISABLE=ergo_aux_once@1.0`` turns them off (the id names them for that
alone)."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the routes by
ROUTE_ID = "ergo_aux_once@1.0"

_RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
_WORKER = "vllm.v1.worker.gpu_worker.Worker"
_DFLASH = "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"


def _staged(runner):
    """The runner's Ergo model and its aux buffer, where the routes take the runner; else why not."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    target = getattr(getattr(runner, "model", None), "model", None)
    staging = getattr(target, "aux_staging", None)
    manager = getattr(runner, "cudagraph_manager", None)
    if (
        staging is None
        or not getattr(target, "use_aux_staging", False)
        or not getattr(runner, "use_aux_hidden_state_outputs", False)
        or manager is None
        or not getattr(manager, "is_last_pp_rank", True)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    count, width = len(target.aux_hidden_state_layers), target.config.hidden_size
    if staging.dim() != 2 or staging.shape[1] != count * width or not staging.is_contiguous():
        return FallbackReason.OUT_OF_CONTRACT
    # the widest graph the manager captures (the rows its persistent buffers take)
    widest = max((d.num_tokens for descs in manager._capture_descs.values() for d in descs), default=0)
    if widest > staging.shape[0]:
        return FallbackReason.OUT_OF_CONTRACT
    return target, staging, count, width


@vllm_route(
    f"{_WORKER}._compile_or_warm_up_model",
    f"{_RUNNER}.capture_model",
    versions=(_ERGO_NIGHTLY,),
    group=ROUTE_ID,
)
def _capture_model(self, *, profile_only=False):
    """vLLM's capture, the graph manager's aux buffers and the speculator's staged rows set to the model's buffer."""
    staged = _staged(self)
    if isinstance(staged, FallbackReason):
        return staged
    _, staging, count, width = staged
    speculator = getattr(self, "speculator", None)
    rows = getattr(speculator, "_aux_staging", None)
    if rows is not None and (
        rows.shape[1] != staging.shape[1] or rows.dtype != staging.dtype or rows.shape[0] > staging.shape[0]
    ):
        rows = None  # a speculator staging rows the model's buffer cannot hold: its own, and vLLM's concatenation
    # an inference tensor (the model's first forward made it); the worker calls this outside inference_mode
    with torch.inference_mode():
        staging.zero_()
    self.cudagraph_manager.aux_hidden_states = [staging[:, i * width : (i + 1) * width] for i in range(count)]
    if rows is not None:
        speculator._aux_staging = staging[: rows.shape[0]]
    return original(_capture_model)(self, profile_only=profile_only)


@vllm_route(
    f"{_DFLASH}._prepare_graph_replay",
    f"{_DFLASH}._store_hidden_states",
    versions=(_ERGO_NIGHTLY,),
    group=ROUTE_ID,
)
def _store_hidden_states(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):
    """vLLM's _store_hidden_states where the aux hidden states already are the staged rows: their concatenation left
    out (a copy onto itself), the rows past the graph's combined as vLLM does."""
    staging = self._aux_staging
    if not num_graph_tokens or staging is None or not aux_hidden_states:
        return FallbackReason.OUT_OF_CONTRACT
    start = min(num_tokens, num_graph_tokens)
    if not _in_place([h[:start] for h in aux_hidden_states], staging[:start]):
        return FallbackReason.OUT_OF_CONTRACT
    if start == num_tokens:
        return None
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import _concat_columns

    hidden_states = self.model.combine_hidden_states(
        _concat_columns([h[start:num_tokens] for h in aux_hidden_states]).to(self.dtype)
    )
    self.hidden_states[start:num_tokens].copy_(hidden_states)
    return None


def _in_place(parts: list[torch.Tensor], out: torch.Tensor) -> bool:
    """Whether ``torch.cat(parts, dim=-1)`` would write ``out`` with what it holds: the parts are its adjacent column
    slices, in order."""
    if out.dim() != 2 or out.stride(1) != 1 or not parts:
        return False
    width, size = parts[0].shape[-1], out.element_size()
    return width * len(parts) == out.shape[1] and all(
        p.dim() == 2
        and p.dtype == out.dtype
        and p.shape == (out.shape[0], width)
        and p.stride() == out.stride()
        and p.data_ptr() == out.data_ptr() + i * width * size
        for i, p in enumerate(parts)
    )

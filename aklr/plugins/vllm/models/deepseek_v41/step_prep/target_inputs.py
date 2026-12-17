# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's inputs of a step in one launch (vLLM's ``GPUModelRunner.prepare_inputs``): the logits' rows
(``expand_idx_mapping``), the positions and sequence lengths (``prepare_pos_seq_lens``), and the input ids and the
logits' indices (``combine_sampled_and_draft_tokens``).

``prepare_inputs`` launches the three one after the other (the first only when drafts are scheduled), each a program a
request (the second one more, which zeroes the sequence lengths after the batch); the third reads the sequence
lengths the second wrote. The route holds the first two back and, at the third, launches vLLM's three kernels as one
kernel's parts, a program a request (``kernels.target_inputs``): each program writes its request's positions and
sequence length, its logits' rows, and then, past a barrier, its input ids and logits' indices, which read its sequence
length.

What the route leaves to vLLM, each held call then run as vLLM runs it and in vLLM's order (the held ones first; a
held ``expand_idx_mapping``'s rows copied into the tensors vLLM was handed):

- a process without DeepSeek-V4.1's DSpark speculator, or a call inside a CUDA graph capture;
- a call out of that order; a batch with prefills (``prepare_prefill_inputs`` comes before its positions): a prompt's
  step, whose forward a launch less does not shorten, and whose shape is new at nearly every such step, where its
  check would wait for the device;
- calls that do not read the same requests, query offsets, logits' offsets and sequence lengths;
- a shape (the requests, the logits, the blocks) whose first launch did not leave every byte of every output as vLLM's
  launches do (``checks.same_writes``).

``AKLR_DISABLE=deepseek_v41_target_inputs@1.0`` turns the routes off."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.step_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.step_prep.speculators import draft_speculators

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the routes by
ROUTE_ID = "deepseek_v41_target_inputs@1.0"
_VERSIONS = ("0.35.0",)
_GROUP = "deepseek_v41.target_inputs"
_RUNNER = "vllm.v1.worker.gpu.model_runner"
_PREPARE = f"{_RUNNER}.GPUModelRunner.prepare_inputs"
# the calls held back, in order: ("expand", its arguments, the rows and positions handed to vLLM),
# ("positions", its arguments)
_HELD: list[tuple] = []
# whether prepare_prefill_inputs ran since the last positions: the batch being prepared has prefills
_PREFILL = [False]


def _release() -> None:
    """Run the held calls as vLLM does, in their order."""
    held = list(_HELD)
    _HELD.clear()
    for kind, args, *handed in held:
        if kind == "expand":
            for out, ran in zip(handed[0], original(_expand)(*args), strict=True):
                out.copy_(ran)
        else:
            original(_positions)(*args)


def _taken() -> bool:
    return (
        ROUTE_ID not in env.disabled_contracts()
        and not torch.cuda.is_current_stream_capturing()
        and bool(draft_speculators())
    )


def _one_step(expand: tuple | None, positions: tuple, combine: tuple) -> bool:
    """Whether the calls read the same requests, query offsets, logits' offsets and sequence lengths."""
    idx_mapping, query_start_loc, _, _, seq_lens = positions
    if (
        combine[1] is not idx_mapping
        or combine[3] is not query_start_loc
        or combine[4].data_ptr() != seq_lens.data_ptr()
        or combine[9] not in (0, 1)
    ):
        return False
    return expand is None or (
        expand[0] is idx_mapping and expand[2] is combine[7] and expand[1] == combine[8]
    )


@vllm_route(_PREPARE, f"{_RUNNER}.expand_idx_mapping", versions=_VERSIONS, group=_GROUP)
def _expand(idx_mapping, total_num_logits, cu_num_logits, max_expand_len):
    _release()
    if not _taken():
        return FallbackReason.OUT_OF_CONTRACT
    handed = (
        idx_mapping.new_empty(total_num_logits),
        torch.empty(total_num_logits, dtype=torch.int32, device=idx_mapping.device),
    )
    _HELD.append(("expand", (idx_mapping, total_num_logits, cu_num_logits, max_expand_len), handed))
    return handed


@vllm_route(_PREPARE, f"{_RUNNER}.prepare_pos_seq_lens", versions=_VERSIONS, group=_GROUP)
def _positions(idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens):
    prefill, _PREFILL[0] = _PREFILL[0], False
    if prefill or [kind for kind, *_ in _HELD] not in ([], ["expand"]) or not _taken():
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    _HELD.append(("positions", (idx_mapping, query_start_loc, num_computed_tokens, pos, seq_lens)))
    return None


@vllm_route(_PREPARE, f"{_RUNNER}.prepare_prefill_inputs", versions=_VERSIONS, group=_GROUP)
def _prefill(
    input_ids,
    next_prefill_tokens,
    idx_mapping,
    query_start_loc,
    all_token_ids,
    prefill_len,
    num_computed_tokens,
):
    """A batch with prefills: what is held runs first, then vLLM's, and its positions and input ids are vLLM's."""
    _release()
    _PREFILL[0] = True
    return FallbackReason.OUT_OF_CONTRACT


@vllm_route(_PREPARE, f"{_RUNNER}.combine_sampled_and_draft_tokens", versions=_VERSIONS, group=_GROUP)
def _combine(
    input_ids,
    idx_mapping,
    last_sampled_tokens,
    query_start_loc,
    seq_lens,
    prefill_len,
    draft_tokens,
    cu_num_logits,
    num_logits,
    num_new_sampled_tokens=1,
):
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    combine = (
        input_ids,
        idx_mapping,
        last_sampled_tokens,
        query_start_loc,
        seq_lens,
        prefill_len,
        draft_tokens,
        cu_num_logits,
        num_logits,
        num_new_sampled_tokens,
    )
    held = list(_HELD)
    _HELD.clear()
    kinds = [entry[0] for entry in held]
    expand = held[0] if kinds == ["expand", "positions"] else None
    if (
        kinds not in (["positions"], ["expand", "positions"])
        or not _taken()
        or not _one_step(expand and expand[1], held[-1][1], combine)
    ):
        _HELD.extend(held)
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    logits_indices = torch.empty(num_logits, dtype=torch.int64, device=input_ids.device)
    handed = () if expand is None else expand[2]
    positions = held[-1][1]

    def vllms() -> None:
        if expand is not None:
            for out, ran in zip(handed, original(_expand)(*expand[1]), strict=True):
                out.copy_(ran)
        original(_positions)(*positions)
        logits_indices.copy_(original(_combine)(*combine))

    def ours() -> None:
        kernels.target_inputs(expand and (*expand[1], *handed), positions, combine, logits_indices)

    outputs = [*handed, positions[3], positions[4], input_ids, logits_indices]
    key = (
        "deepseek_v41_target_inputs",
        expand is not None and expand[1][3],
        idx_mapping.shape[0],
        num_logits,
        draft_tokens.shape[-1],
        num_new_sampled_tokens,
    )
    if verdict(key, lambda: same_writes(outputs, vllms, ours), "DeepSeek-V4.1 target inputs in one launch"):
        ours()
    else:
        vllms()
    return logits_indices

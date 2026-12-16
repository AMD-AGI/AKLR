# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's inputs of its KV cache groups in one launch (vLLM's ``prepare_dflash_inputs``).

``DFlashSpeculator.propose`` calls ``prepare_dflash_inputs`` once for each of the draft's KV cache groups (three for
DeepSeek-V4.1-Flash: a group a draft layer), one after the other with nothing between, each a launch of
``_prepare_dflash_inputs_kernel``. The calls differ only in the group's query and context slot mappings, block table,
block size and block stride. The route holds the calls back until the loop's last (the group the context slot
mapping is the speculator's row of) and launches vLLM's kernel for all of them at once (``kernels.prepare_inputs``).

What the route leaves to vLLM, each call then run as vLLM does and in vLLM's order (the held ones first):

- a speculator other than DSpark's of DeepSeek-V4.1 (vLLM's ``DSparkDeepseekV4ForCausalLM`` on ROCm), or one of a
  single group;
- a call out of the loop's order, or a loop whose calls differ in anything but the group's arguments;
- a slot mapping or block table of another dtype than vLLM's (int64, int32);
- a shape (the groups, the grid's blocks, the context-parallel layout, the anchor layout) whose first launch did not
  leave every byte of every output as vLLM's launches do (``checks.same_writes``, on that step's own inputs).

``AKLR_DISABLE=deepseek_v41_draft_inputs@1.0`` turns the route off."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.draft_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.draft_prep.speculators import speculator

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v41_draft_inputs@1.0"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.dflash.speculator"
# the arguments of prepare_dflash_inputs that are the group's: query_slot_mapping, context_slot_mapping,
# block_table, block_size, block_stride
_GROUPS_OWN = frozenset((1, 3, 16, 17, 18))
# the outputs of every group (input_buffers' are read from it) and of one (query and context slot mappings)
_SHARED_OUTPUTS = (2, 4, 5, 6, 7, 8)
_BUFFERS = ("input_ids", "positions", "is_padding", "query_start_loc", "seq_lens")
# the arguments of this loop's calls held back so far, in order
_HELD: list[tuple] = []


def _release() -> None:
    """Run the held calls as vLLM does, in their order."""
    held = list(_HELD)
    _HELD.clear()
    for call in held:
        original(_prepare_dflash_inputs)(*call)


def _group(input_buffers, context_slot_mapping) -> tuple[int, int] | None:
    """(the group, of how many) a call of a DeepSeek-V4.1 DSpark speculator's loop is for, by its context slot
    mapping, which is the speculator's row of the group; None for any other call."""
    spec = speculator(lambda spec: spec.input_buffers is input_buffers)
    if spec is None:
        return None
    rows = spec._context_slot_mappings
    groups = len(spec.draft_kv_cache_group_ids)
    found = (
        i
        for i in range(groups)
        if rows[i].data_ptr() == context_slot_mapping.data_ptr()
        and rows[i].shape == context_slot_mapping.shape
    )
    group = next(found, None)
    return None if group is None else (group, groups)


def _one_loop(calls: list[tuple]) -> bool:
    """Whether ``calls`` are one loop's: the same but for the groups' own arguments, of vLLM's dtypes."""
    first = calls[0]
    for call in calls:
        if call[1].dtype != torch.int64 or call[3].dtype != torch.int64 or call[16].dtype != torch.int32:
            return False
        for i, (ours, firsts) in enumerate(zip(call, first, strict=True)):
            if i in _GROUPS_OWN or ours is firsts:
                continue
            if (
                not isinstance(ours, (bool, int, type(None)))
                or type(ours) is not type(firsts)
                or ours != firsts
            ):
                return False
    return True


def _launch(calls: list[tuple]) -> None:
    """vLLM's writes of ``calls``, in one launch where every byte of the shape's first was vLLM's, else as vLLM
    does."""
    from aklr.plugins.vllm.models.deepseek_v41.draft_prep import kernels

    first = calls[0]
    input_batch, num_query_per_req, num_reqs_override = first[9], first[23], first[29]
    # prepare_dflash_inputs' own grid
    num_reqs = input_batch.num_reqs if num_reqs_override is None else num_reqs_override
    if not _one_loop(calls) or not 0 < num_reqs <= input_batch.num_reqs:
        _HELD.extend(calls)
        _release()
        return
    max_target_query_len = int(input_batch.num_scheduled_tokens[:num_reqs].max())
    num_blocks = -(-(max_target_query_len + num_query_per_req) // kernels.PREPARE_BLOCK)
    outputs = [getattr(first[0], name) for name in _BUFFERS] + [first[i] for i in _SHARED_OUTPUTS]
    outputs += [call[i] for call in calls for i in (1, 3)]

    def vllms() -> None:
        for call in calls:
            original(_prepare_dflash_inputs)(*call)

    def ours() -> None:
        kernels.prepare_inputs(calls, num_reqs, num_blocks)

    key = ("deepseek_v41_draft_inputs", len(calls), num_blocks, first[20], first[21], first[28])
    if verdict(key, lambda: same_writes(outputs, vllms, ours), "DSpark draft inputs in one launch"):
        ours()
    else:
        vllms()


@vllm_route(
    f"{_SPECULATOR}.DFlashSpeculator.propose",
    f"{_SPECULATOR}.prepare_dflash_inputs",
    versions=("0.35.0",),
)
def _prepare_dflash_inputs(
    input_buffers,
    query_slot_mapping,
    context_positions,
    context_slot_mapping,
    sample_indices,
    sample_pos,
    sample_idx_mapping,
    temperature,
    seeds,
    input_batch,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    input_temperature,
    input_seeds,
    block_table,
    block_size,
    block_stride,
    cp_rank,
    cp_size,
    cp_interleave,
    parallel_drafting_token_id,
    num_query_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    sample_from_anchor=False,
    num_reqs_override=None,
):
    if ROUTE_ID in env.disabled_contracts():
        _release()
        return FallbackReason.DISABLED
    found = _group(input_buffers, context_slot_mapping)
    if found is None or found[1] < 2:
        _release()
        return FallbackReason.OUT_OF_CONTRACT
    group, groups = found
    if group != len(_HELD):
        # not the loop's next call: what was held runs first, then this call is the start of a loop or vLLM's
        _release()
        if group != 0:
            return FallbackReason.OUT_OF_CONTRACT
    _HELD.append(
        (
            input_buffers,
            query_slot_mapping,
            context_positions,
            context_slot_mapping,
            sample_indices,
            sample_pos,
            sample_idx_mapping,
            temperature,
            seeds,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            input_temperature,
            input_seeds,
            block_table,
            block_size,
            block_stride,
            cp_rank,
            cp_size,
            cp_interleave,
            parallel_drafting_token_id,
            num_query_per_req,
            num_speculative_steps,
            max_num_reqs,
            max_num_tokens,
            max_model_len,
            sample_from_anchor,
            num_reqs_override,
        )
    )
    if group == groups - 1:
        calls = list(_HELD)
        _HELD.clear()
        _launch(calls)
    return None

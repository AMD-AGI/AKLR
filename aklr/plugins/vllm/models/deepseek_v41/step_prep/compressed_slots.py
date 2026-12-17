# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's compressed slot mappings, each in one launch (vLLM's ``get_compressed_slot_mapping``, which the
metadata builds of DeepSeek-V4.1's compressed MLA groups and of its indexer call).

With a buffer, ``get_compressed_slot_mapping`` fills all of it with -1 (``fill_``), then launches
``CompressedSlotMappingKernel``, a program a request, which writes every token of its request: its compressed
state's slot or -1. The route launches vLLM's kernel as the first programs of one kernel whose programs after them
write -1 to the rest of the buffer, from the batch's last token on (``kernels.compressed_slots``): every byte the
fill and the kernel leave, in one launch.

What the route leaves to vLLM: a process without DeepSeek-V4.1's DSpark speculator, a call inside a CUDA graph
capture or without a buffer, a buffer that is not one contiguous run of int64, a batch of more tokens than its
requests' verifies have rows (a prompt's step, whose forward a launch less does not shorten, and whose token count is
new at nearly every such step, where its check would wait for the device), and a shape (the requests, the tokens,
the buffer, the ratio, block size and context-parallel layout) whose first launch did not leave every byte of the
buffer as vLLM's fill and launch do (``checks.same_writes``).

``AKLR_DISABLE=deepseek_v41_compressed_slots@1.0`` turns the route off."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.step_prep.checks import same_writes, verdict
from aklr.plugins.vllm.models.deepseek_v41.step_prep.speculators import draft_speculators

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v41_compressed_slots@1.0"
_VERSIONS = ("0.35.0",)
_GROUP = "deepseek_v41.compressed_slots"
_SPARSE_MLA = "vllm.models.deepseek_v41.sparse_mla"
_INDEXER = "vllm.v1.attention.backends.mla.indexer"


@vllm_route(
    f"{_SPARSE_MLA}.DeepseekV4SparseMLAMetadataBuilder.build",
    f"{_SPARSE_MLA}.get_compressed_slot_mapping",
    versions=_VERSIONS,
    group=_GROUP,
)
@vllm_route(
    f"{_INDEXER}.DeepseekV32IndexerMetadataBuilder.build",
    f"{_INDEXER}.get_compressed_slot_mapping",
    versions=_VERSIONS,
    group=_GROUP,
)
def _slots(
    num_tokens,
    slot_mapping,
    query_start_loc,
    seq_lens,
    block_table,
    block_size,
    compress_ratio,
    out=None,
    dcp_world_size=1,
    cp_interleave=1,
):
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    specs = draft_speculators()
    if (
        out is None
        or torch.cuda.is_current_stream_capturing()
        or not specs
        or num_tokens > block_table.shape[0] * (specs[0].num_speculative_steps + 1)
        or out.dtype != torch.int64
        or out.dim() != 1
        or not out.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    call = (
        num_tokens,
        slot_mapping,
        query_start_loc,
        seq_lens,
        block_table,
        block_size,
        compress_ratio,
        out,
        dcp_world_size,
        cp_interleave,
    )

    def vllms() -> None:
        # the call's own (a route's callee is one of two bindings of the same vLLM function)
        original(_slots, f"{_SPARSE_MLA}.get_compressed_slot_mapping")(*call)

    def ours() -> None:
        kernels.compressed_slots(call)

    key = (
        "deepseek_v41_compressed_slots",
        num_tokens,
        block_table.shape[0],
        out.numel(),
        block_size,
        compress_ratio,
        dcp_world_size,
        cp_interleave,
    )
    if verdict(
        key, lambda: same_writes([out], vllms, ours), "DeepSeek-V4.1 compressed slot mapping in one launch"
    ):
        ours()
    else:
        vllms()
    return out[:num_tokens]

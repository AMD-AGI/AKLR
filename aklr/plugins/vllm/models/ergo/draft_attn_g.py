# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft attention at one request on fewer workgroups, a route with no op behind it.

Ergo's AMD path runs each draft layer's attention as amd_kernels' ``swa_draft_block_bf16kv`` (vLLM's
``akr_spec.draft_attention_forward``, the ``akr_draft_attention`` op). Up to 8 requests it launches ``lds_merge``'s
main over G workgroups, G the GPU's CU count, the requests' window chunk pairs shared out among them, each workgroup's
4 waves taking its pairs and leaving one partial slot, then the combine, which reads every slot of a request. A
request's window holds at most 1025 pairs (8k1k decoding: 257 to 289), so at one request on an MI355X most of the 1024
waves of 256 workgroups take none, while the combine reads all 256 slots. The route launches the same two kernels on
the same partials with G from ``WORKGROUPS``: at one request 128, a wave one pair up to 512 pairs, the combine half the
slots. On one MI355X (cold KV, both kernels in a CUDA graph) that is 15.4 to 15.6 us against 18.6 to 18.7 at 8k1k, and
1.08 to 1.21x from 12k tokens to a full window. A request's output is still its slots merged in workgroup order, as
many slots as G, so its bits can differ from amd_kernels' by the merge's rounding (an ulp of bf16).

The calls ``draft_attention_forward`` makes meet the asserts of amd_kernels' host by construction (a bf16 cache, which
``draft_attention_reason`` requires, TRITON_ATTN's int32 metadata, views of the op's query and output, no split
count). Another request count, a draft attention other than the measured one (6 query rows, a causal window of 32768
keys, 64-token pages), or a GPU with fewer CUs than G (whose partials hold that many slots) is amd_kernels' own.
``AKLR_DISABLE=ergo_draft_attn_g@1.0`` turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import numpy as np
import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["ROUTE_ID", "WORKGROUPS"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_draft_attn_g@1.0"
_DRAFT = "amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# main's and the combine's G by request count; at 2 requests none below the CU count is as fast where both windows
# are full (2050 pairs)
WORKGROUPS = {1: 128}
# the draft attention measured: query rows a request, the causal window, tokens a KV page
_MEASURED = (6, 32768, True, 64)


@vllm_route(
    "vllm.models.ergo.amd.akr_spec.draft_attention_forward",
    f"{_DRAFT}.swa_draft_block_bf16kv",
    versions=(_ERGO_NIGHTLY,),
)
def swa_draft_block_bf16kv(
    q, kv_cache, block_table, seq_lens, ql, sm_scale, window, causal, output, splits=None
):
    """amd_kernels' few-request path (``host._swa_draft_merge``) with ``WORKGROUPS``' G for the CU count."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    workgroups = WORKGROUPS.get(seq_lens.shape[0])
    if workgroups is None:
        return FallbackReason.NO_WORKLOAD
    from amd_kernels.attention.swa_draft_block_bf16kv_gqa8_d128_w32k import host

    if (ql, window, causal, kv_cache.shape[2]) != _MEASURED or workgroups > host._cu_count(q.device):
        return FallbackReason.OUT_OF_CONTRACT
    num_reqs = seq_lens.shape[0]
    part = host._merge_partials(q.device)
    c = float(np.float32(sm_scale) * np.float32(host._kernel.LOG2E))
    stream = torch.cuda.current_stream(q.device)
    host._run(
        host._merge_main(ql, window, causal, kv_cache.shape[2]),
        q.data_ptr(),
        kv_cache.data_ptr(),
        block_table.data_ptr(),
        seq_lens.data_ptr(),
        part.data_ptr(),
        part.numel() * 4,
        num_reqs,
        workgroups,
        block_table.stride(0),
        kv_cache.stride(0) * 2,
        c,
        stream,
    )
    host._run(
        host._merge_combine(ql, *host.merge_combine_cfg(num_reqs)),
        seq_lens.data_ptr(),
        part.data_ptr(),
        part.numel() * 4,
        output.data_ptr(),
        num_reqs,
        workgroups,
        stream,
    )
    return None

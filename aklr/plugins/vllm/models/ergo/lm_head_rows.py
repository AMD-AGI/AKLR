# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's FP32 lm_head at the DSpark draft's 6 and 48 rows, run as 7 and 56, a route with no op behind it.

Ergo runs its lm_head with ``head_dtype`` float32, so vLLM's ``LogitsProcessor._apply_head`` projects the bf16 rows
with ``torch.mm(rows, lm_head.weight.t(), out_dtype=torch.float32)`` through the vocab-parallel [32768, 8192] shard
the target and the draft share, ROCm's Tensile picking the kernel by the row count. At 7 to 112 rows its pick reads
the 512 MiB at 86 to 90 us; at 6 and 48 rows, the draft's at concurrency 1 and 8, it picks a kernel that takes 116
and 119 us (inference1's measurement of the served torch.mm, 12-17). The route hands those two row counts to the
same torch.mm with zero rows below them, 7 and 56 rows, and returns the leading rows: each row's logits still one
float32 accumulation of its own dot products, by the kernel Tensile picks for the padded count. Every other row
count, and any projection vLLM makes otherwise (another ``head_dtype``, a bias, a quantized lm_head, a weight
amd_kernels permuted, a device vLLM does not take torch.mm on), is vLLM's own. The lm_head's quant method is judged
as vLLM's ``_apply_head`` judges it, by isinstance: Ergo's daily recipe serves it with amd_kernels' route
``ergo_lm_head``, whose ``ErgoShuffledLmHeadMethod`` subclasses ``UnquantizedEmbeddingMethod`` and, with an FP32
head, leaves the weight in rows (``akr_shuffled`` False) for vLLM's torch.mm.
``AKLR_DISABLE=ergo_lm_head_rows@1.0`` turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["PADDED_ROWS", "ROUTE_ID"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_lm_head_rows@1.0"
_LOGITS = "vllm.model_executor.layers.logits_processor.LogitsProcessor"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# the rows torch.mm is given in their place, where it runs faster with the zero rows than without
PADDED_ROWS = {6: 7, 48: 56}


@vllm_route(f"{_LOGITS}._get_logits", f"{_LOGITS}._apply_head", versions=(_ERGO_NIGHTLY,))
def _apply_head(self, lm_head, hidden_states, embedding_bias):
    """vLLM's FP32 projection of the rows through the lm_head, at PADDED_ROWS' row counts with the padded count."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod
    from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod
    from vllm.platforms import current_platform

    if (
        self.head_dtype != torch.float32
        or hidden_states.dtype != torch.bfloat16
        or embedding_bias is not None
        # the quant methods whose weight vLLM's FP32 head reads as it is, subclasses included (vLLM's own test)
        or not isinstance(lm_head.quant_method, (UnquantizedEmbeddingMethod, UnquantizedLinearMethod))
        or getattr(lm_head, "akr_shuffled", False)
        # where vLLM projects with torch.mm into float32 (else it casts both operands)
        or not current_platform.is_cuda_alike()
        or hidden_states.device.type != current_platform.device_type
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows = hidden_states.reshape(-1, hidden_states.shape[-1])
    padded = PADDED_ROWS.get(rows.shape[0])
    if padded is None:
        return FallbackReason.NO_WORKLOAD
    zeros = rows.new_zeros(padded - rows.shape[0], rows.shape[1])
    logits = torch.mm(torch.cat([rows, zeros]), lm_head.weight.t(), out_dtype=torch.float32)
    return logits[: rows.shape[0]].reshape(*hidden_states.shape[:-1], -1)

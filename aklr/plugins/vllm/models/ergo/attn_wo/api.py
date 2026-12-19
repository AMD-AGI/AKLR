# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.attn_proj_prefill.api import ergo_attn_proj_prefill
from aklr.plugins.vllm.models.ergo.attn_wo.contract import ERGO_ATTN_WO

__all__ = ["ergo_attn_wo"]

_ATTENTION = "vllm.models.ergo.amd.attention.ErgoAttention"
_KERNELS = "vllm.models.ergo.amd.akr_attention.ErgoAttentionKernels"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# the most rows of ergo_attn_wo's contract (vLLM's skinny route); more go to ergo_attn_proj_prefill
_SKINNY_ROWS = 512


@api(ERGO_ATTN_WO)
def ergo_attn_wo(x, weight, *, storage="row_major", out=None): ...


@vllm_route(f"{_ATTENTION}.forward", f"{_KERNELS}.wo_proj", versions=(_ERGO_NIGHTLY,))
def _wo_proj(self, layer, a):
    """The layer's wo as one op call on the weight vLLM packed for amd_kernels (ergo_attn_wo up to 512 rows,
    ergo_attn_proj_prefill above), then the all-reduce vLLM's path has. A layer without that weight (route
    attn_wo_skinny off) or with dual weights is vLLM's."""
    from vllm.distributed import tensor_model_parallel_all_reduce

    if self.wo_packed is None or self.dual:
        return FallbackReason.OUT_OF_CONTRACT
    if a.shape[0] > _SKINNY_ROWS:
        # a prefill step's rows: the projection op of any row count on the same packed weight (no unpacking); without
        # an impl that reads it, on the row-major weight vLLM unpacks into its scratch, as its own path does
        out = ergo_attn_proj_prefill(a, self.wo_packed, storage="ergo_vllm")
        if isinstance(out, FallbackReason):
            from vllm.models.ergo.amd.akr_attention import _stock_gemm, _unpacked

            w = _unpacked(self.wo_packed)
            out = ergo_attn_proj_prefill(a, w, storage="row_major")
            if isinstance(out, FallbackReason):  # vLLM's own GEMM on the weight already unpacked
                out = _stock_gemm(a, w)
    else:
        out = ergo_attn_wo(a, self.wo_packed, storage="ergo_vllm")
    if isinstance(out, FallbackReason):
        return out
    if layer.wo.reduce_results and layer.wo.tp_size > 1:
        out = tensor_model_parallel_all_reduce(out)
    return out

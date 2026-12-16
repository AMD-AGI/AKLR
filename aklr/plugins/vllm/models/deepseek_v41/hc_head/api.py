# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's head's api and its vLLM routes.

vLLM 0.35.0's ``DSparkDeepseekV4Model.forward`` settles the post its last layer owes on the mHC streams
(``mhc_post_torch``) and collapses them by the last pre-mix (``DeepseekV4DecoderLayer._hc_collapse``), the streams
read by nothing else between. ``_post`` leaves the post owed: it returns the streams' buffer unwritten and keeps the
post's operands for ``_collapse``, which serves both calls in one op call. A collapse that does not take the post it
was left (the op declines, or another tensor) has the post settled first, so it runs vLLM's own collapse on vLLM's
own streams."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.deepseek_v41.hc_head.contract import DEEPSEEK_V41_HC_HEAD
from aklr.plugins.vllm.models.deepseek_v41.hc_head.reference import HC

__all__ = ["deepseek_v41_hc_head"]

_DSPARK = "vllm.models.deepseek_v41.amd.dspark"
_CALLER = f"{_DSPARK}.DSparkDeepseekV4Model.forward"
# the post _post leaves is the collapse's to settle: the two routes stand or fall together
_GROUP = "deepseek_v41_hc_head"
# by device: the post a draft's _post left owed, (the streams' buffer, x, residual, post, comb)
_OWED: dict[torch.device, tuple[torch.Tensor, ...]] = {}


@api(DEEPSEEK_V41_HC_HEAD)
def deepseek_v41_hc_head(x, residual, post, comb, pre, out=None): ...


def _contiguous_f32(*tensors) -> bool:
    return all(t.dtype == torch.float32 and t.is_contiguous() for t in tensors)


@vllm_route(_CALLER, f"{_DSPARK}.mhc_post_torch", versions=("0.35.0",), group=_GROUP)
def _post(x, residual, post_layer_mix, comb_res_mix):
    """The streams' buffer, unwritten, the post owed to ``_collapse``; vLLM's post where the op cannot take it."""
    rows, width = x.shape if x.dim() == 2 else (0, 0)
    if (
        rows == 0
        or x.dtype != torch.bfloat16
        or residual.dtype != torch.bfloat16
        or residual.shape != (rows, HC, width)
        or post_layer_mix.shape != (rows, HC, 1)
        or comb_res_mix.shape != (rows, HC, HC)
        or not (x.is_contiguous() and residual.is_contiguous())
        or not _contiguous_f32(post_layer_mix, comb_res_mix)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    streams = torch.empty_like(residual)
    _OWED[x.device] = (streams, x, residual, post_layer_mix, comb_res_mix)
    return streams


@vllm_route(
    _CALLER,
    "vllm.models.deepseek_v41.amd.model.DeepseekV4DecoderLayer._hc_collapse",
    versions=("0.35.0",),
    group=_GROUP,
)
def _collapse(x, pre_mix):
    """The head in one op call where ``x`` is the streams ``_post`` left owed; else vLLM's collapse, the post
    settled first."""
    owed = _OWED.pop(x.device, None)
    if owed is None:
        return FallbackReason.OUT_OF_CONTRACT
    streams, *post = owed
    if streams is x and pre_mix.shape == (x.shape[0], HC) and _contiguous_f32(pre_mix):
        out = deepseek_v41_hc_head(*post, pre_mix)
        if not isinstance(out, FallbackReason):
            return out
    from vllm.model_executor.kernels.mhc.torch import mhc_post_torch

    streams.copy_(mhc_post_torch(*post))
    return FallbackReason.OUT_OF_CONTRACT

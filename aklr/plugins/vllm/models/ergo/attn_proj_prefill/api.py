# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""``ergo_attn_proj_prefill``, and the route of the shared expert's down projection to it (the wo's is
``attn_wo``'s route, past its skinny rows)."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.ergo.attn_proj_prefill.contract import ERGO_ATTN_PROJ_PREFILL

__all__ = ["ergo_attn_proj_prefill"]

_MOE = "vllm.models.ergo.amd.moe.ErgoMoE"
_ERGO_NIGHTLY = "0.35.0rc1.dev928"


@api(ERGO_ATTN_PROJ_PREFILL)
def ergo_attn_proj_prefill(x, weight, *, storage="row_major", out=None): ...


@vllm_route(f"{_MOE}._forward_amd_kernels", f"{_MOE}._shared_partial", versions=(_ERGO_NIGHTLY,))
def _shared_partial(self, x):
    """The rank's partial of the shared expert on rows amd_kernels' relu² MLP does not take (a prefill step's): vLLM's
    up projection and relu², then the down projection as one op call on the stock linear's own weight; vLLM's down
    projection where the op does not serve."""
    import torch
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    mlp = self.akr_shared
    down = self.shared_down_proj
    w = down.weight
    if (
        (mlp is not None and mlp.serves(x))
        or not isinstance(
            down.quant_method, UnquantizedLinearMethod
        )  # a subclass too: Ergo's path may swap one in
        or getattr(down, "bias", None) is not None
        or getattr(w, "is_shuffled", False)  # a weight AITER shuffled in place is not row-major
        or w.dtype != torch.bfloat16
    ):
        return FallbackReason.OUT_OF_CONTRACT
    h = self.shared_act_fn(self.shared_up_proj(x)[0])
    out = ergo_attn_proj_prefill(h, down.weight, storage="row_major")
    if isinstance(out, FallbackReason):
        return down.quant_method.apply(down, h)
    return out

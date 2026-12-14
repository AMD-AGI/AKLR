# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.moe_shared_add.contract import MOE_SHARED_ADD

__all__ = ["moe_shared_add"]

_RUNNER = "vllm.model_executor.layers.fused_moe.runner.moe_runner.MoERunner"


@api(MOE_SHARED_ADD)
def moe_shared_add(shared, routed, routed_scaling_factor=1.0, out=None): ...


@vllm_route(
    f"{_RUNNER}.forward", f"{_RUNNER}._maybe_apply_routed_scale_to_output", versions=("0.34.0", "0.35.0")
)
def _maybe_apply_routed_scale_to_output(self, shared_output, fused_output):
    """The routed output scaled and added to the shared output in one launch, handed back as the routed output with
    no shared output: ``forward`` then takes it as the layer's sum, as it would have taken
    ``shared_output + fused_output``. Only where ``forward`` adds the two right after (no routed output transform
    between) and vLLM scales the routed output (its float16 path scales the shared output down instead)."""
    if shared_output is None or self.routed_scaling_factor == 1.0 or self.routed_output_transform is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if (
        fused_output.dtype != torch.bfloat16
        or shared_output.dtype != torch.bfloat16
        or fused_output.dim() != 2
        or shared_output.shape != fused_output.shape
        or not shared_output.is_contiguous()
        or not fused_output.is_contiguous()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    out = moe_shared_add(shared_output, fused_output, routed_scaling_factor=float(self.routed_scaling_factor))
    if isinstance(out, FallbackReason):
        return out
    return None, out

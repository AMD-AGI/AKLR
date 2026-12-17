# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft MLP's api; its vLLM route is the draft layers' (``draft_layers``)."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.ergo.draft_mlp.contract import ERGO_DRAFT_MLP

__all__ = ["ergo_draft_mlp"]


@api(ERGO_DRAFT_MLP)
def ergo_draft_mlp(
    branch, residual, norm_weight, gate_up_weight, down_weight, eps=1e-12, residual_out=None, partial=None
): ...


def _args(layer, branch, residual):
    norm, mlp = layer.post_attention_layernorm, layer.mlp
    return dict(
        branch=branch,
        residual=residual,
        norm_weight=norm.weight,
        gate_up_weight=mlp.gate_up_proj.weight,
        down_weight=mlp.down_proj.weight,
        eps=float(norm.variance_epsilon),
    )


def _outputs(residual: torch.Tensor) -> dict[str, torch.Tensor]:
    return dict(residual_out=torch.empty_like(residual), partial=torch.empty_like(residual))

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft front's api; its vLLM route is the draft layers' (``draft_layers``)."""

from __future__ import annotations

import torch

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.ergo.draft_front.contract import ERGO_DRAFT_FRONT

__all__ = ["ergo_draft_front"]


@api(ERGO_DRAFT_FRONT)
def ergo_draft_front(
    branch,
    residual,
    norm_weight,
    qkv_weight,
    q_norm_weight,
    k_norm_weight,
    cos_sin_cache,
    positions,
    slot_mapping,
    kv_cache,
    eps=1e-12,
    residual_out=None,
    q=None,
): ...


def _args(layer, branch, residual, positions, slot_mapping, kv_cache):
    norm, attn = layer.input_layernorm, layer.self_attn
    return dict(
        branch=branch,
        residual=residual,
        norm_weight=norm.weight,
        qkv_weight=attn.qkv_proj.weight,
        q_norm_weight=attn.q_norm.weight,
        k_norm_weight=attn.k_norm.weight,
        cos_sin_cache=attn.rotary_emb.cos_sin_cache,
        positions=positions,
        slot_mapping=slot_mapping,
        kv_cache=kv_cache,
        eps=float(norm.variance_epsilon),
    )


def _outputs(layer, residual: torch.Tensor) -> dict[str, torch.Tensor]:
    attn = layer.self_attn
    q = torch.empty(
        (residual.shape[0], attn.num_heads, attn.head_dim), dtype=residual.dtype, device=residual.device
    )
    return dict(residual_out=torch.empty_like(residual), q=q)

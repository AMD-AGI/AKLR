# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The launch's entry, which ``post_attn_route`` calls."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.models.kimi_k3.post_attn.contract import KIMI_K3_POST_ATTN

__all__ = ["kimi_k3_post_attn"]


@api(KIMI_K3_POST_ATTN)
def kimi_k3_post_attn(
    core,
    prefix,
    bank,
    o_weight,
    res_proj_weight,
    res_norm_weight,
    post_norm_weight,
    router_weight,
    correction_bias,
    latent_down_weight,
    shared_gate_up_weight,
    shared_down_weight,
    w1,
    w1_scale,
    w2,
    w2_scale,
    latent_norm_weight,
    latent_up_weight,
    topk=16,
    tp_size=1,
    n_blocks=8,
    new_block=False,
    eps=1e-5,
    out=None,
): ...

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The layer kernel's api."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.layer_post.contract import KIMI_K3_LAYER_POST

__all__ = ["kimi_k3_layer_post"]


@api(KIMI_K3_LAYER_POST)
def kimi_k3_layer_post(
    core,
    prefix,  # the attention's output folded in, in place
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
    tp_size=8,
    n_blocks=8,
    new_block=False,
    eps=1e-5,
    out=None,
): ...

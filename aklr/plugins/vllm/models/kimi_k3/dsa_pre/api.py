# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA head kernel's api. Its route is the layer kernels' (``layer_post.api``): the head runs in front of
vLLM's own DSA attention inside a step that route serves."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.dsa_pre.contract import KIMI_K3_DSA_PRE

__all__ = ["kimi_k3_dsa_pre"]


@api(KIMI_K3_DSA_PRE)
def kimi_k3_dsa_pre(
    prefix,  # the pending output folded in, in place
    delta,
    bank,  # a starting block's row written in place
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    qkv_weight,
    gate_weight,
    q_norm_weight,
    kv_norm_weight,
    key_norm_weight,
    key_norm_bias,
    kv_cache,  # the rows' records stored in place
    kv_slots,
    n_blocks=8,
    write_bank=False,
    storage="row_major",
    eps=1e-5,
    q_c=None,
    kv_c=None,
    index_key=None,
    index_weights=None,
    gate=None,
): ...

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The launch's entry, which ``dsa_front_route`` calls."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.models.kimi_k3.k31_dsa_front.contract import KIMIK3_DSA_FRONT

__all__ = ["kimik3_dsa_front"]


@api(KIMIK3_DSA_FRONT)
def kimik3_dsa_front(
    prefix,
    bank,  # a starting block's row written in place
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    qkv_a_weight,
    q_a_norm_weight,
    kv_a_norm_weight,
    q_b_weight,
    kc_weight,
    g_weight,
    k_gate_weight,
    wq_b_weight,
    k_norm_weight,
    k_norm_bias,
    out_cache_loc,
    index_k_cache,
    n_blocks=8,
    write_bank=False,
    tp_size=8,
    eps=1e-5,
    k_norm_eps=1e-6,
    q_nope=None,
    q_pe=None,
    q_latent=None,
    x=None,
    k_nope=None,
    k_pe=None,
    gate=None,
    q_fp8=None,
    head_weights=None,
): ...

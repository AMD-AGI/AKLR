# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The launches' entry functions, which ``spec.py`` calls."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.sglang.monokernels.kimik3.contract import (
    KIMIK3_KDA_FRONT,
    KIMIK3_MLA_FRONT,
    KIMIK3_POST_ATTN,
)

__all__ = ["kimik3_kda_front", "kimik3_mla_front", "kimik3_post_attn"]


@api(KIMIK3_POST_ATTN)
def kimik3_post_attn(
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


@api(KIMIK3_KDA_FRONT)
def kimik3_kda_front(
    prefix,
    bank,  # a starting block's row written in place
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    qkvg_weight,
    bfa_weight,
    fb_weight,
    conv_weight,
    conv_state,  # written in place
    cache_indices,
    conv_window,  # written in place
    window_indices,
    a_log,
    dt_bias,
    ssm_state,
    ring_v,  # the rings written in place
    ring_k,
    ring_g,
    ring_beta,
    onorm_weight,
    n_blocks=8,
    write_bank=False,
    eps=1e-5,
    scale=128**-0.5,
    lower_bound=-5.0,
    core=None,
): ...


@api(KIMIK3_MLA_FRONT)
def kimik3_mla_front(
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
    n_blocks=8,
    write_bank=False,
    tp_size=1,
    eps=1e-5,
    q_packed=None,
    k_nope8=None,
    k_pe8=None,
    gate=None,
): ...

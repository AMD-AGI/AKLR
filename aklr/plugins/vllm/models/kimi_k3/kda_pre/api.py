# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The KDA pre-layer kernel's api: the layer's in-projection in bf16, or vLLM's fp8_per_channel one."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.kda_pre.contract import KIMI_K3_KDA_PRE, KIMI_K3_KDA_PRE_FP8

__all__ = ["kimi_k3_kda_pre", "kimi_k3_kda_pre_fp8"]


@api(KIMI_K3_KDA_PRE)
def kimi_k3_kda_pre(
    prefix,  # the pending output folded in, in place
    delta,
    bank,  # a starting block's row written in place
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    in_weight,
    fb_weight,
    conv_weight,
    states,  # the requests' convolution inputs and the tokens' recurrent states written in place
    a_log,
    dt_bias,
    onorm_weight,
    state_indices,
    num_accepted_tokens,
    n_blocks=8,
    write_bank=False,
    storage="row_major",
    eps=1e-5,
    lower_bound=-5.0,
    core=None,
): ...


@api(KIMI_K3_KDA_PRE_FP8)
def kimi_k3_kda_pre_fp8(
    prefix,  # the pending output folded in, in place
    delta,
    bank,  # a starting block's row written in place
    res_proj_weight,
    res_norm_weight,
    in_norm_weight,
    in_weight,  # float8_e4m3fn, its rows scaled by in_scale
    in_scale,
    fb_weight,
    conv_weight,
    states,  # the requests' convolution inputs and the tokens' recurrent states written in place
    a_log,
    dt_bias,
    onorm_weight,
    state_indices,
    num_accepted_tokens,
    n_blocks=8,
    write_bank=False,
    storage="row_major",
    eps=1e-5,
    lower_bound=-5.0,
    core=None,
): ...

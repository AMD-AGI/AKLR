# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The KDA pre-layer kernel's api."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.kda_pre.contract import KIMI_K3_KDA_PRE

__all__ = ["kimi_k3_kda_pre"]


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

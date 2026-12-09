# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The api of the attention residual on a tensor-parallel partial. Its kernel waits inside itself on every other rank
of the group, so every rank must call it at the same point with the same shapes and attributes, and must take the
dispatcher's verdict alike: the caller (Kimi-K3's route on ``KimiLinearModel.forward``) agrees it over the TP group,
sets the group up through the serving kernel's ``runtime.setup`` before that kernel's first call, and watches its
FAILED word after every step."""

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.kimi_k3.attn_res_all_reduce.contract import KIMI_K3_ATTN_RES_ALL_REDUCE

__all__ = ["kimi_k3_attn_res_all_reduce"]


@api(KIMI_K3_ATTN_RES_ALL_REDUCE)
def kimi_k3_attn_res_all_reduce(
    partial,
    prefix,
    bank,
    score_norm_weight,
    score_proj_weight,
    n_valid_rows=8,
    write_bank=False,
    has_prefix=True,
    norm_weight=None,
    score_eps=1e-5,
    norm_eps=1e-5,
    tp_size=8,
    out=None,
): ...

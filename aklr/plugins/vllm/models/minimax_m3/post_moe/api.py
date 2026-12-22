# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The post-MoE all-reduce and norm's api. Its route is the decode MoE half's (``minimax_m3.moe_half``), which calls
it after the MoE where vLLM's glue calls ``DecodeGlue._post_moe``; its group's peer memory is set up by the glue's
setup route (``minimax_m3.glue_front``), over vLLM's TP group, before the first call.

The kernel keeps its group's state in its own sources (their ``runtime.py``): every rank calls it on one stream a
device, the same number of times, as vLLM's forward does (its graph replays too)."""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from aklr.plugins.vllm.models.minimax_m3.post_moe.contract import MINIMAX_M3_POST_MOE_NORM

__all__ = ["minimax_m3_post_moe_norm"]


@api(MINIMAX_M3_POST_MOE_NORM)
def minimax_m3_post_moe_norm(
    moe_out,
    residual,
    norm_weight,
    tp_size=4,
    eps=1e-6,
    x_q=None,
    x_scale=None,
    residual_out=None,
): ...

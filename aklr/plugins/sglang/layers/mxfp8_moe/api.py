# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route
from aklr.plugins.sglang.layers.mxfp8_moe.contract import MXFP8_MOE_SWIGLU_OAI
from aklr.plugins.sglang.models import moe_blocks

__all__ = ["mxfp8_moe_swiglu_oai"]


@api(MXFP8_MOE_SWIGLU_OAI)
def mxfp8_moe_swiglu_oai(
    hidden_states,
    w13,
    w13_scale,
    w2,
    w2_scale,
    topk_weights,
    topk_ids,
    ep_size=1,
    swiglu_alpha=1.702,
    swiglu_beta=1.0,
    swiglu_limit=7.0,
    out=None,
): ...


@sglang_route("sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95.fused_moe_mxfp8_native", versions=("0.5.23",))
def _fused_moe_mxfp8_native(
    hidden_states,
    w13,
    w13_scale,
    w2,
    w2_scale,
    topk_weights,
    topk_ids,
    *,
    alpha,
    beta,
    limit,
    no_combine=False,
    expert_map=None,
    sanitize_topk_ids=True,
):
    """The experts of an MXFP8 MoE on SGLang's Triton runner (gfx950) as one op call. SGLang's function
    returns this rank's share, which its caller all-reduces, as the op's out is.

    The runner passes ``sanitize_topk_ids`` when the ids may name another rank's experts: under expert
    parallelism, where SGLang's standard dispatcher has already mapped them to this rank's experts and -1, so
    that sanitizing leaves them as they are. The op takes them so, with the group's size as ``ep_size``."""
    if (
        # the routes' outputs apart, not their sum
        no_combine
        # global ids mapped to this rank's here, not by the dispatcher
        or expert_map is not None
        or _fused_swiglu_quantize()
        or moe_blocks.runtime_falls_back()
    ):
        return FallbackReason.OUT_OF_CONTRACT
    ep_size = _expert_parallel_size() if sanitize_topk_ids else 1
    if sanitize_topk_ids and ep_size == 1:
        # ids sanitized without expert parallelism: none the dispatcher mapped, so none the op describes
        return FallbackReason.OUT_OF_CONTRACT
    return mxfp8_moe_swiglu_oai(
        hidden_states,
        w13,
        w13_scale,
        w2,
        w2_scale,
        topk_weights,
        topk_ids,
        ep_size=ep_size,
        swiglu_alpha=alpha,
        swiglu_beta=beta,
        swiglu_limit=limit,
    )


def _expert_parallel_size() -> int:
    """The ranks of SGLang's expert-parallel group."""
    from sglang.srt.distributed.parallel_state import get_moe_expert_parallel_world_size

    return get_moe_expert_parallel_world_size()


def _fused_swiglu_quantize() -> bool:
    """Whether SGLang quantizes the SwiGLU's float32 output to MXFP8 without the bf16 rounding the op has
    (SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8, off by default), which it reads at every call."""
    from sglang.srt.environ import envs

    return envs.SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8.get()

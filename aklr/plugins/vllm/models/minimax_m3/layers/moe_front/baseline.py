# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import functools
from typing import Any

import torch

from aklr.plugins.vllm.models.minimax_m3.tp_baseline import MiniMaxM3TpBaseline, aiter_on


class MiniMaxM3MoEFrontBaseline(MiniMaxM3TpBaseline):
    """What vLLM runs for the front: the one kernel of its decode glue at the row counts it is built for, else
    the all-reduce, the norm, the router, the choice of the experts and aiter's sort one by one.
    """

    def run(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        router_weight: torch.Tensor,
        expert_bias: torch.Tensor,
        eps: float,
        top_k: int,
        route_scale: float,
    ) -> tuple[torch.Tensor, ...]:
        with aiter_on():
            # on use: AKLR also loads without vLLM
            from vllm.models.minimax_m3.amd.glue import kernel
            from vllm.models.minimax_m3.amd.glue.decode import WIDTHS

            rows, hidden = hidden_states.shape
            experts = router_weight.shape[0]
            built_for = (
                kernel.TP,
                kernel.HIDDEN,
                kernel.EXPERTS,
                kernel.TOPK,
                kernel.EPS,
                kernel.ROUTED_SCALE,
            )
            ranks = torch.distributed.get_world_size()
            if rows not in WIDTHS or (ranks, hidden, experts, top_k, eps, route_scale) != built_for:
                return _one_by_one(
                    hidden_states, residual, norm_weight, router_weight, expert_bias, eps, top_k, route_scale
                )
            glue = _decode_glue(type(self).group, rows)
            width = glue.bufs[rows]
            weights = (norm_weight, router_weight, expert_bias)
            width.compiled(*glue._args(width, hidden_states, residual, *weights, 1))
            routes = (width.ids, width.w, width.sids, width.sw, width.seids, width.nv)
            return (width.res_out, width.xn, width.xq, width.xsc, *routes, width.moe_buf)

    def metrics(self, inputs: dict[str, Any], ms: float) -> dict[str, float]:
        """GB/s of a rank's rows summed."""
        return {"GB/s": inputs["hidden_states"].nbytes / ms / 1e6}


@functools.cache
def _decode_glue(group: Any, rows: int) -> Any:
    """vLLM's decode glue set up for one row count, on every rank at once."""
    from vllm.models.minimax_m3.amd.glue.decode import DecodeGlue

    glue = DecodeGlue((rows,), group, torch.device("cuda", torch.cuda.current_device()))
    glue.setup()
    return glue


def _one_by_one(
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    norm_weight: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    eps: float,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, ...]:
    """The calls of MiniMaxM3DecoderLayer.forward and of MiniMaxM3MoE.forward down to the experts'."""
    from aiter import biased_grouped_topk
    from aiter.fused_moe import moe_sorting
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.models.minimax_m3.amd.ops import gemma_fused_add_rmsnorm_mxfp8_and_bf16

    rows, hidden = hidden_states.shape
    x_q, x_scale, normed, residual_out = gemma_fused_add_rmsnorm_mxfp8_and_bf16(
        tensor_model_parallel_all_reduce(hidden_states), residual, norm_weight, eps
    )
    logits = torch.nn.functional.linear(normed.float(), router_weight)
    weights = torch.empty((rows, top_k), dtype=torch.float32, device=normed.device)
    ids = torch.empty((rows, top_k), dtype=torch.int32, device=normed.device)
    biased_grouped_topk(logits, expert_bias, weights, ids, 1, 1, True, route_scale)
    entries = moe_sorting(ids, weights, router_weight.shape[0], hidden, normed.dtype, block_size=16)
    return (residual_out, normed, x_q, x_scale, ids, weights, *entries[:5])

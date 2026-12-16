# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from functools import cache

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.layers.moe_fp8_experts import api as moe_fp8_experts
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.deepseek_v2.contract import (
    DEEPSEEK_V2_FP8_MOE,
    DEEPSEEK_V2_MXFP4_MOE,
)

__all__ = ["deepseek_v2_fp8_moe", "deepseek_v2_mxfp4_moe"]


@api(DEEPSEEK_V2_MXFP4_MOE)
def deepseek_v2_mxfp4_moe(
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk,
    num_expert_group,
    topk_group,
    renormalize,
    scoring_func,
    routed_scaling_factor,
): ...


@api(DEEPSEEK_V2_FP8_MOE)
def deepseek_v2_fp8_moe(
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk,
    num_expert_group,
    topk_group,
    renormalize,
    scoring_func,
    routed_scaling_factor,
): ...


@sglang_route(
    "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal",
    versions=(">=0.5.23.dev20261120",),
)
def _moe_forward_normal(
    self,
    hidden_states,
    gemm_output_zero_allocator=None,
    input_ids=None,
    input_ids_global=None,
    skip_shared_experts=False,
    use_vision_topk=False,
    return_moe_output=False,
    leave_output_sum=False,
):
    """The MoE's router, top-k and experts, the shared one last, as one op call; then
    forward_normal's all-reduce unless a later step sums the ranks. A block that holds its shared
    expert apart from the routed ones (expert parallelism) is not that op's: its shard of the
    shared expert is offered to its experts' call instead (``_experts_with_shard``)."""
    if skip_shared_experts or use_vision_topk or return_moe_output or leave_output_sum:
        return FallbackReason.OUT_OF_CONTRACT
    if _forward_normal_falls_back(self):
        if not _holds_a_shard(self, hidden_states):
            return FallbackReason.OUT_OF_CONTRACT
        return _experts_with_shard(
            self, hidden_states, gemm_output_zero_allocator, input_ids, input_ids_global
        )
    op, arguments = _moe_call(self, hidden_states)
    out = op(**arguments)
    if isinstance(out, FallbackReason) or not self.reduce_results:
        return out
    from sglang.srt.layers.moe import post_experts_all_reduce

    return post_experts_all_reduce(out)


# the experts' formats the ops take: Quark's MXFP4, fp8 at a scale per 128 x 128 block
_EXPERT_FORMATS = ("QuarkW4A4MXFp4MoE", "Fp8MoEMethod")


def _forward_normal_falls_back(mlp) -> bool:
    # a rank's share of the experts (expert parallelism) or the routed ones alone (the shared
    # expert apart) are another shape than the op's w1, which holds the shared one last
    return (
        moe_blocks.masks_padded_rows()
        or moe_blocks.runtime_falls_back()
        or moe_blocks.experts_fall_back(mlp.experts, _EXPERT_FORMATS)
        or mlp._fuse_shared_experts_inside_sbo
        or mlp.is_hash
        or mlp.gate.e_score_correction_bias_vl is not None
    )


_SHARD_FIELDS = (
    "_fuse_shared_experts_inside_sbo",
    "_shared_expert_tp1",
    "routed_scaling_factor_fused_in_topk",
    "_moe_quant_once_enabled",
    "_forward_shared_experts",
)


def _holds_a_shard(mlp, hidden_states) -> bool:
    """Whether ``mlp`` runs a shard of its shared expert beside its experts' call as
    ``fp8_moe_experts_ep_shared`` adds one: a clamped fp8 MLP with a scale per 128 x 128 block and
    no bias, on the rows the experts take, whose output sglang adds to the experts' unscaled, the
    ranks summed after. What the experts' call must be is its own route's to check."""
    import torch

    shared = getattr(mlp, "shared_experts", None)
    if (
        shared is None
        # an sglang whose block does not say these runs its shared expert another way
        or not all(hasattr(mlp, name) for name in _SHARD_FIELDS)
        or hidden_states.shape[0] == 0
        or mlp.num_fused_shared_experts != 0
        or mlp._fuse_shared_experts_inside_sbo
        or mlp._shared_expert_tp1
        # sglang would scale the experts' output, the shard not
        or not mlp.routed_scaling_factor_fused_in_topk
        # the shard's rows quantized by an earlier launch, at other scales than the op's
        or mlp._moe_quant_once_enabled()
        or getattr(hidden_states, "_hip_mxfp8_operand", None) is not None
        or moe_blocks.experts_format(mlp.experts) != "Fp8MoEMethod"
        # a shard the call does not add runs after the experts here, on rows they must not have written
        or not moe_blocks.runs_on_aiter(mlp.experts)
        or shared.swiglu_limit is None
        or shared.is_replicated
        or shared.down_proj.reduce_results
    ):
        return False
    return all(
        linear.weight.dtype == torch.float8_e4m3fn
        and linear.weight.dim() == 2
        and getattr(linear, "weight_scale_inv", None) is not None
        and linear.bias is None
        for linear in (shared.gate_up_proj, shared.down_proj)
    )


def _experts_with_shard(mlp, hidden_states, gemm_output_zero_allocator, input_ids, input_ids_global):
    """forward_normal with the shard of the shared expert offered to the experts' call: sglang's
    own router, top-k and experts, the shared expert left out, the offer open around them. Where
    the experts' call added the shard (the runner's route in
    ``layers/moe_topk/dsv4_moe_experts_route.py``), its output is the block's; where it did not,
    sglang's shared expert runs and is added as forward_normal adds it. Then the all-reduce unless
    a later step sums the ranks."""
    shared = mlp.shared_experts
    with moe_fp8_experts.shared_expert(
        shared.gate_up_proj.weight,
        shared.gate_up_proj.weight_scale_inv,
        shared.down_proj.weight,
        shared.down_proj.weight_scale_inv,
        shared.swiglu_limit,
    ) as offer:
        # entered through this route again, which leaves a forward without the shared expert to sglang
        out = mlp.forward_normal(
            hidden_states,
            gemm_output_zero_allocator,
            input_ids,
            input_ids_global,
            skip_shared_experts=True,
            return_moe_output=True,
        ).routed
    if not offer.taken:
        out += mlp._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
    if not mlp.reduce_results:
        return out
    from sglang.srt.layers.moe import post_experts_all_reduce

    return post_experts_all_reduce(out)


def _moe_call(mlp, hidden_states):
    """The op for the experts' format, and its arguments: the module's weights and input."""
    experts, routing = mlp.experts, mlp.topk.topk_config
    grouped = routing.use_grouped_topk
    arguments = {
        "hidden_states": hidden_states,
        "router_weight": mlp.gate.weight,
        "correction_bias": _topk_bias(routing, hidden_states.dtype),
        "w1": experts.w13_weight,
        "w2": experts.w2_weight,
        "topk": routing.top_k - moe_blocks.fused_shared_experts(routing),
        "num_expert_group": routing.num_expert_group if grouped else 1,
        "topk_group": routing.topk_group if grouped else 1,
        "renormalize": routing.renormalize,
        "scoring_func": routing.scoring_func,
        "routed_scaling_factor": mlp.routed_scaling_factor,
    }
    if moe_blocks.experts_format(experts) == "Fp8MoEMethod":
        return deepseek_v2_fp8_moe, {
            **arguments,
            "w1_scale": experts.w13_weight_scale_inv,
            "w2_scale": experts.w2_weight_scale_inv,
        }
    return deepseek_v2_mxfp4_moe, {
        **arguments,
        "w1_scale": experts.w13_weight_scale,
        "w2_scale": experts.w2_weight_scale,
    }


@cache
def _native_preserves_fp32_bias():
    # Distribution metadata is constant for a serving process; do not read it
    # again on every layer of every forward.
    # The separately verified 0.5.23 release still casts bias to BF16; 1.0.0 keeps an fp32 bias
    # fp32 (select_experts).
    return sglang_version_matches(sglang_version(), (">=0.5.23.dev20261120,!=0.5.23",))


def _topk_bias(routing, logits_dtype):
    """The bias select_experts gives its native router on this verified version."""
    if _native_preserves_fp32_bias():
        return routing.correction_bias

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import _use_aiter

    if _use_aiter and routing.use_grouped_topk and not envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.get():
        return routing.correction_bias_for_dtype(logits_dtype)
    return routing.correction_bias

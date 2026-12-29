# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, DistOperator, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.moe.baseline import MuseSparkMoEBlockBaseline
from aklr.plugins.vllm.models.muse_spark.layers.moe.initializer import MuseSparkMoEBlockInitializer
from aklr.plugins.vllm.models.muse_spark.layers.moe.reference import MuseSparkMoEBlockReference

m = Axis(name="m", description="tokens, the same on every rank")
h = Axis(name="h", description="the model's hidden size")
d = Axis(name="d", description="pooled width: the experts' hidden size")
r = Axis(name="r", description="routes of a token: top_k")
experts = Axis(name="experts", description="the server's routed experts")
n = Axis(name="n", description="the server's routed experts, then one slot no GPU holds")

e = Axis(name="e", description="experts this GPU holds")
g = Axis(name="g", description="rows of an expert's gate-up weight: its gate rows, then its up rows")
d_bytes = Axis(name="d_bytes", description="bytes of d fp4 codes, two a byte")
i_bytes = Axis(name="i_bytes", description="bytes of an expert's intermediate size in fp4 codes, two a byte")
d_groups = Axis(name="d_groups", description="32-groups of d")
i_groups = Axis(name="i_groups", description="32-groups of an expert's intermediate size")


def _held_as_vllm_does(cls: type[Operator], call: dict[str, Any]) -> bool:
    """Whether the experts' weights are marked shuffled and the sizes are those of gate and up."""
    sizes = cls.axis_sizes(call)
    return (
        getattr(call["w1"], "is_shuffled", False) is True
        and getattr(call["w2"], "is_shuffled", False) is True
        and sizes["g"] == 2 * 2 * sizes["i_bytes"]  # gate and up, two columns a byte
        and sizes["d"] == 2 * sizes["d_bytes"]
        and all(sizes[f"{name}_bytes"] == 16 * sizes[f"{name}_groups"] for name in ("d", "i"))
        and all(sizes[name] % 32 == 0 for name in ("g", "d"))
        and all(sizes[f"{name}_groups"] % 8 == 0 for name in ("d", "i"))
        and (sizes["n"] - 1) % sizes["e"] == 0
    )


class MuseSparkMoEBlock(DistOperator):
    """The whole MoE of a Muse Spark layer whose experts are in MXFP4, in an expert-parallel server."""

    name = "vllm.muse_spark_moe@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "pooled = bf16(hidden_states @ pooler_weight.T). score = sigmoid(hidden_states @"
            " router_weight.T), in float32; a token's topk_ids are the top_k experts of the largest"
            " score + expert_bias, the largest first and the lower expert of two alike; its"
            " topk_weights are those experts' scores, without the bias, / (their sum + division_eps) *"
            " route_scale. x = bf16(pooled * rsqrt(mean(pooled ** 2 over d) + pre_eps) *"
            " (pre_norm_weight + pre_gain_center)), in float32. The output of a route is"
            " down(silu(gate(x)) * up(x)) of its expert's rows of w1 and w2, unweighted: each linear's"
            " input is quantized to MXFP4 as aiter does it, per 32 columns of a row at a scale of the"
            " least power of two not under their largest magnitude / 6, the values to the nearest fp4."
            " The routed experts are expert-parallel: a GPU holds those expert_mask marks. This is the"
            " apply of vLLM's MuseSparkAiterExperts (vllm/models/muse_spark/amd/muse_moe_runner.py) on"
            " gfx950 with MXFP4 weights and activations, before the post-expert norm, the router's"
            " weights and the sums over the routes and the GPUs. The weights and scales are as vLLM"
            " keeps them after loading. With y = that output, in bf16, * (post_norm_weight +"
            " post_gain_center) for the routes to this rank's experts: partial = bf16(the sum over"
            " them of topk_weights * y * rsqrt(mean(y ** 2 over d) + post_eps)); out = bf16(bf16(the"
            " sum of the ranks' partials) @ unpooler_weight.T). This is vLLM's MuseSparkMoE.forward"
            " (vllm/models/muse_spark/amd/model.py), the all-reduce of the tensor parallel group"
            " included, and the topk_ids it hands its router's capture_fn. Every rank returns the same"
            " bits"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, h),
                dtypes=(torch.bfloat16,),
                description="the pre_ffn_norm's output, the same on every rank",
            ),
            "router_weight": Tensor(
                shape=(experts, h),
                dtypes=(torch.float32,),
                description="router.weight, whole on every rank, its output multiplier folded in",
            ),
            "expert_bias": Tensor(
                shape=(experts,),
                dtypes=(torch.float32,),
                description="expert_bias: added to the scores to pick the experts by",
            ),
            "pooler_weight": Tensor(
                shape=(d, h), dtypes=(torch.bfloat16,), description="pooler.weight, whole on every rank"
            ),
            "pre_norm_weight": Tensor(
                shape=(d,),
                dtypes=(torch.bfloat16,),
                description="pre_expert_norm.weight, zero-centred about pre_gain_center",
            ),
            "expert_mask": Tensor(
                shape=(n,),
                dtypes=(torch.int32,),
                description=(
                    "1 for the experts this rank holds, in the order it holds them, else 0, as in the last"
                    " slot"
                ),
            ),
            "w1": Tensor(
                shape=(e, g, d_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description=(
                    "routed_experts.w13_weight: a byte two columns, the low nibble the first, shuffled in"
                    " tiles of 16"
                    " rows x 16 bytes and marked so"
                ),
            ),
            "w1_scale": Tensor(
                shape=(e, g, d_groups),
                dtypes=(torch.uint8,),
                description=(
                    "routed_experts.w13_weight_scale: e8m0, 2 ** (byte - 127) for 32 columns of a row, in the"
                    " order"
                    " of aiter's e8m0_shuffle"
                ),
            ),
            "w2": Tensor(
                shape=(e, d, i_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description="routed_experts.w2_weight, held as w1 is",
            ),
            "w2_scale": Tensor(
                shape=(e, d, i_groups),
                dtypes=(torch.uint8,),
                description="routed_experts.w2_weight_scale, held as w1_scale is",
            ),
            "post_norm_weight": Tensor(
                shape=(d,),
                dtypes=(torch.bfloat16,),
                description="post_expert_norm.weight, zero-centred about post_gain_center",
            ),
            "unpooler_weight": Tensor(
                shape=(h, d), dtypes=(torch.bfloat16,), description="unpooler.weight, whole on every rank"
            ),
            "top_k": Scalar(type=int, description="moe_router.top_k: the routes of a token"),
            "division_eps": Scalar(
                type=float,
                description="moe_router.router_score_division_eps: added to the sum of a token's scores",
            ),
            "route_scale": Scalar(
                type=float, description="moe_router.route_scale: what the weights are times"
            ),
            "pre_eps": Scalar(type=float, description="pre_expert_norm.variance_epsilon"),
            "pre_gain_center": Scalar(
                type=float, description="pre_expert_norm.fused_gain_center: added to pre_norm_weight"
            ),
            "post_eps": Scalar(type=float, description="post_expert_norm.variance_epsilon"),
            "post_gain_center": Scalar(
                type=float, description="post_expert_norm.fused_gain_center: added to post_norm_weight"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, h), dtypes=(torch.bfloat16,), description="the MoE's output", mutable=True
            ),
            "topk_ids": Tensor(
                shape=(m, r),
                dtypes=(torch.int32,),
                description="each route's expert, numbered over the server",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkMoEBlockReference
    baseline = MuseSparkMoEBlockBaseline
    initializer = MuseSparkMoEBlockInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As DistOperator's, for weights held as vLLM holds them for aiter, split evenly over the ranks."""
        if not (super().supports(call) and _held_as_vllm_does(cls, call)):
            return False
        sizes = cls.axis_sizes(call)
        return (
            sizes["experts"] == sizes["n"] - 1 == sizes["e"] * sizes["ranks"]
            and 0 < call["top_k"] <= sizes["experts"]
        )

    @classmethod
    def infer_outputs(cls, call: dict[str, Any]) -> dict[str, torch.Tensor]:
        rows = call["hidden_states"]
        return {
            "out": torch.empty(rows.shape, dtype=rows.dtype, device="meta"),
            "topk_ids": torch.empty((rows.shape[0], call["top_k"]), dtype=torch.int32, device="meta"),
        }

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Operators of Muse Spark's routed experts on one GPU of an expert-parallel server."""

from typing import Any

import torch

from aklr.core.operator import Axis, Definition, Operator, Scalar, Tensor
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.baseline import (
    MuseSparkExpertsBaseline,
    MuseSparkOwnedExpertsMxfp4Baseline,
)
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.initializer import (
    MuseSparkExpertsInitializer,
    MuseSparkOwnedExpertsMxfp4Initializer,
)
from aklr.plugins.vllm.models.muse_spark.layers.moe_experts.reference import (
    MuseSparkExpertsReference,
    MuseSparkOwnedExpertsMxfp4Reference,
    MuseSparkOwnedExpertsReference,
)

m = Axis(name="m", description="tokens")
r = Axis(name="r", description="routes of a token: the router's top_k")
d = Axis(name="d", description="pooled width: the experts' hidden size")
e = Axis(name="e", description="experts this GPU holds")
g = Axis(name="g", description="rows of an expert's gate-up weight: its gate rows, then its up rows")
n = Axis(name="n", description="the server's routed experts, then one slot no GPU holds")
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


def _supported(cls: type[Operator], call: dict[str, Any]) -> bool:
    """_held_as_vllm_does, for a token's routes to experts that differ."""
    sizes = cls.axis_sizes(call)
    return _held_as_vllm_does(cls, call) and sizes["r"] < sizes["n"]


class MuseSparkExperts(Operator):
    """The pre-expert norm and the routed experts of a Muse Spark layer, every route's output written."""

    name = "vllm.muse_spark_experts@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "x = hidden_states * rsqrt(mean(hidden_states ** 2 over d) + eps) * (norm_weight +"
            " gain_center), in float32 and rounded to bf16: vLLM's fused_rmsnorm_expand"
            " (vllm/models/muse_spark/amd/ops/fused_norm_expand.py), which MuseSparkMoE._pool runs"
            " before the experts. The output of a route is down(silu(gate(x)) * up(x)) of its expert's"
            " rows of w1 and w2, unweighted: each linear's input is quantized to MXFP4 as aiter does"
            " it, per 32 columns of a row at a scale of the least power of two not under their largest"
            " magnitude / 6, the values to the nearest fp4. The routed experts are expert-parallel: a"
            " GPU holds those expert_mask marks. This is the apply of vLLM's MuseSparkAiterExperts"
            " (vllm/models/muse_spark/amd/muse_moe_runner.py) on gfx950 with MXFP4 weights and"
            " activations, before the post-expert norm, the router's weights and the sums over the"
            " routes and the GPUs. The weights and scales are as vLLM keeps them after loading. The"
            " routes to experts of other GPUs are zeros in out"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, d), dtypes=(torch.bfloat16,), description="the pooler's output, not normalized"
            ),
            "norm_weight": Tensor(
                shape=(d,),
                dtypes=(torch.bfloat16,),
                description="pre_expert_norm.weight, zero-centred about gain_center",
            ),
            "topk_ids": Tensor(
                shape=(m, r),
                dtypes=(torch.int32,),
                description="a token's experts, distinct, numbered over the server",
            ),
            "expert_mask": Tensor(
                shape=(n,),
                dtypes=(torch.int32,),
                description=(
                    "1 for the experts this GPU holds, in the order it holds them, else 0, as in the last"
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
            "eps": Scalar(type=float, description="pre_expert_norm.variance_epsilon"),
            "gain_center": Scalar(
                type=float, description="pre_expert_norm.fused_gain_center: added to norm_weight"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, r, d),
                dtypes=(torch.bfloat16,),
                description="each route's output, zeros off this GPU",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkExpertsReference
    baseline = MuseSparkExpertsBaseline
    initializer = MuseSparkExpertsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for weights held as vLLM holds them for aiter."""
        return super().supports(call) and _supported(cls, call)


class MuseSparkOwnedExperts(Operator):
    """The pre-expert norm and the routed experts of a Muse Spark layer."""

    name = "vllm.muse_spark_owned_experts@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "x = hidden_states * rsqrt(mean(hidden_states ** 2 over d) + eps) * (norm_weight +"
            " gain_center), in float32 and rounded to bf16: vLLM's fused_rmsnorm_expand"
            " (vllm/models/muse_spark/amd/ops/fused_norm_expand.py), which MuseSparkMoE._pool runs"
            " before the experts. The output of a route is down(silu(gate(x)) * up(x)) of its expert's"
            " rows of w1 and w2, unweighted: each linear's input is quantized to MXFP4 as aiter does"
            " it, per 32 columns of a row at a scale of the least power of two not under their largest"
            " magnitude / 6, the values to the nearest fp4. The routed experts are expert-parallel: a"
            " GPU holds those expert_mask marks. This is the apply of vLLM's MuseSparkAiterExperts"
            " (vllm/models/muse_spark/amd/muse_moe_runner.py) on gfx950 with MXFP4 weights and"
            " activations, before the post-expert norm, the router's weights and the sums over the"
            " routes and the GPUs. The weights and scales are as vLLM keeps them after loading. The"
            " routes to experts of other GPUs may hold anything in out: what reads it takes"
            " expert_mask too"
        ),
        inputs={
            "hidden_states": Tensor(
                shape=(m, d), dtypes=(torch.bfloat16,), description="the pooler's output, not normalized"
            ),
            "norm_weight": Tensor(
                shape=(d,),
                dtypes=(torch.bfloat16,),
                description="pre_expert_norm.weight, zero-centred about gain_center",
            ),
            "topk_ids": Tensor(
                shape=(m, r),
                dtypes=(torch.int32,),
                description="a token's experts, distinct, numbered over the server",
            ),
            "expert_mask": Tensor(
                shape=(n,),
                dtypes=(torch.int32,),
                description=(
                    "1 for the experts this GPU holds, in the order it holds them, else 0, as in the last"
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
            "eps": Scalar(type=float, description="pre_expert_norm.variance_epsilon"),
            "gain_center": Scalar(
                type=float, description="pre_expert_norm.fused_gain_center: added to norm_weight"
            ),
        },
        outputs={
            "out": Tensor(
                shape=(m, r, d),
                dtypes=(torch.bfloat16,),
                description="each route's output, unspecified off this GPU",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkOwnedExpertsReference
    baseline = MuseSparkExpertsBaseline
    initializer = MuseSparkExpertsInitializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for weights held as vLLM holds them for aiter."""
        return super().supports(call) and _supported(cls, call)


class MuseSparkOwnedExpertsMxfp4(Operator):
    """The routed experts on rows already in MXFP4, the routes of this GPU's experts alone written."""

    name = "vllm.muse_spark_owned_experts_mxfp4@1"
    requires = {"vllm": "==0.35.0"}
    definition = Definition(
        description=(
            "x is a1 at the scales a1_scale: the rows of a token-sharded step as"
            " MuseSparkMoE._gather_mxfp4 leaves them, normalized and in MXFP4, taken by the first"
            " linear as they are. The output of a route is down(silu(gate(x)) * up(x)) of its expert's"
            " rows of w1 and w2, unweighted: each linear's input is quantized to MXFP4 as aiter does"
            " it, per 32 columns of a row at a scale of the least power of two not under their largest"
            " magnitude / 6, the values to the nearest fp4. The routed experts are expert-parallel: a"
            " GPU holds those expert_mask marks. This is the apply of vLLM's MuseSparkAiterExperts"
            " (vllm/models/muse_spark/amd/muse_moe_runner.py) on gfx950 with MXFP4 weights and"
            " activations, before the post-expert norm, the router's weights and the sums over the"
            " routes and the GPUs. The weights and scales are as vLLM keeps them after loading. The"
            " routes to experts of other GPUs may hold anything in out: what reads it takes"
            " expert_mask too"
        ),
        inputs={
            "a1": Tensor(
                shape=(m, d_bytes),
                dtypes=(torch.float4_e2m1fn_x2,),
                description="a row a token: a byte two columns, the low nibble the first",
            ),
            "a1_scale": Tensor(
                shape=(m, d_groups),
                dtypes=(torch.float8_e8m0fnu,),
                description="a1's scale per 32 columns, in their order",
            ),
            "topk_ids": Tensor(
                shape=(m, r),
                dtypes=(torch.int32,),
                description="a token's experts, distinct, numbered over the server",
            ),
            "expert_mask": Tensor(
                shape=(n,),
                dtypes=(torch.int32,),
                description=(
                    "1 for the experts this GPU holds, in the order it holds them, else 0, as in the last"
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
        },
        outputs={
            "out": Tensor(
                shape=(m, r, d),
                dtypes=(torch.bfloat16,),
                description="each route's output, unspecified off this GPU",
                mutable=True,
            ),
        },
    )

    reference = MuseSparkOwnedExpertsMxfp4Reference
    baseline = MuseSparkOwnedExpertsMxfp4Baseline
    initializer = MuseSparkOwnedExpertsMxfp4Initializer

    @classmethod
    def supports(cls, call: dict[str, Any]) -> bool:
        """As Operator's, for weights held as vLLM holds them for aiter."""
        return super().supports(call) and _supported(cls, call)

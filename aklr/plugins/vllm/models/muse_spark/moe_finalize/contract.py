# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE finalize on one expert-parallel rank, as vLLM runs it on ROCm (``MuseSparkTopKWeightAndReduce.apply``,
``models/muse_spark/amd/muse_moe_runner.py``): the post-expert RMSNorm of each route's expert output, weight first,
times the route's router weight, summed over the row's routes, before the all-reduce over the ranks.

Each rank holds the outputs of the routes to its own experts. The routes to the others' experts hold zeros where the
experts wrote every route (``muse_spark_moe``, aiter's fused_moe), which vLLM's finalize reads and adds, and anything
at all where the experts wrote the rank's routes only (``muse_spark_moe_owned``). The op takes which experts the rank
holds (the experts' own mask) and the routes' experts, and reads the rank's routes alone, under EP8 one route in
eight on average: the other routes are outside its inputs, whatever they hold."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    ExpertMaskDistribution,
    FiniteDistribution,
    IntRangeDistribution,
    tolerance,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.muse_spark.moe_finalize.baseline import MuseSparkMoeFinalizeBaseline
from aklr.plugins.vllm.models.muse_spark.moe_finalize.reference import MuseSparkMoeFinalizeReference

__all__ = ["CONTRACTS", "MUSE_SPARK_MOE_FINALIZE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_FINITE = FiniteDistribution()

MUSE_SPARK_MOE_FINALIZE = OpContract(
    contract_id="muse_spark_moe_finalize@1.0",
    description=(
        "One expert-parallel rank's finalize of the MoE's routes. A route k of a row is the rank's when "
        "expert_mask[topk_ids[:, k]] is 1. With g = norm_weight + gain_center and y = routed[:, k] * g: out = "
        "bf16(sum over the row's routes k that are the rank's of topk_weights[:, k] * y * rsqrt(mean(y**2) + eps)), "
        "the mean over the pooled axis, the sum in float32. The other routes are not read and may hold anything, "
        "NaN and Inf included: a row without a route of the rank's is zeros."
    ),
    op_type="moe_finalize",
    axes={
        "n_tokens": axis("Rows of the step.", 1, 65536, is_var=True, any_size=True),
        "topk": axis("Routes per row.", 1, 32),
        "model_dim": axis("The pooled width: the experts' hidden size.", 128, 16384, multiple_of=128),
        "global_experts": axis(
            "expert_mask's length: the group's routed experts, then vLLM's always-masked slot.", 3, 1025
        ),
    },
    attrs={
        "ep_size": attr(
            "Ranks of the expert-parallel group.",
            8,
            1,
            2,
            4,
            16,
            default=8,
            param_name="ep_size",
            abbrev="ep",
        ),
    },
    # vLLM's expert map gives each rank an equal block of the routed experts
    constraints=("topk < global_experts", "(global_experts - 1) % ep_size == 0"),
    inputs={
        "routed": TensorSpec(
            description="Each route's expert output on this rank, unweighted (vLLM's route output), finite on the "
            "rank's own routes; the routes to other ranks' experts are not read and may hold anything.",
            shape=("n_tokens", "topk", "model_dim"),
            dtype=_BF16,
            # of the rank's own routes. Every route is drawn N(0, 1), the other ranks' too (not vLLM's zeros): a
            # kernel that reads one of them adds it to the row and fails the check
            distribution=_FINITE,
        ),
        "topk_weights": TensorSpec(
            description="Each route's router weight.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
        ),
        "topk_ids": TensorSpec(
            description="Each row's routed experts, distinct within a row: global ids.",
            shape=("n_tokens", "topk"),
            dtype=_I32,
            distribution=IntRangeDistribution(lo="0", hi="global_experts - 2", distinct=True),
        ),
        "expert_mask": TensorSpec(
            description="1 for the experts this rank holds, 0 elsewhere and in the last slot (the experts' mask).",
            shape=("global_experts",),
            dtype=_I32,
            distribution=ExpertMaskDistribution(local_experts="(global_experts - 1) // ep_size"),
            lifetime="weight",
        ),
        "norm_weight": TensorSpec(
            description="The post-expert RMSNorm's gain, before gain_center is added; applied before the norm.",
            shape=("model_dim",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "eps": ScalarSpec(
            description="The post-expert RMSNorm's epsilon.",
            dtype=DType.FLOAT32,
            interval=(1e-12, 1e-3),
            default=1e-8,
        ),
        "gain_center": ScalarSpec(
            description="Added to norm_weight: 1 for a zero-centered gain.",
            dtype=DType.FLOAT32,
            values=(0.0, 1.0),
            default=1.0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The rank's finalized rows, before the all-reduce over the ranks.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="routed", param_name="out_dtype"),
            # the float32 sums over the pooled axis and the routes in another order round apart at a bf16 tie
            error_bounds=tolerance(DType.BFLOAT16),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    reference=MuseSparkMoeFinalizeReference(),
    baseline=MuseSparkMoeFinalizeBaseline(),
)

CONTRACTS = (MUSE_SPARK_MOE_FINALIZE,)

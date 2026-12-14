# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE front as vLLM runs it on ROCm, from the layer's normalized hidden rows to the experts' inputs
(``MuseSparkMoE.forward`` before its experts, ``models/muse_spark/amd/model.py``).

vLLM computes the router's logits (``MuseSparkMoE._router_logits``: an fp32 GEMM on the fp32 router weight), the
pooled rows (``MuseSparkMoE._pool``: the pooler, a bf16 GEMM) and each row's routes (``MuseSparkRouter``: sigmoid,
the bias for the selection only, the top-k, the scores normalized to sum 1), three launches on every rank, each rank
reading the whole router and pooler. Every rank holds the same weights and the same rows, so the op states them as
shared: a kernel may compute a share of the logits and of the pooled columns on each rank and hand them round. The
pre-expert norm is not the op's: the experts' op applies it."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    ToleranceBound,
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
from aklr.plugins.vllm.models.muse_spark.moe_front.baseline import MuseSparkMoeFrontBaseline
from aklr.plugins.vllm.models.muse_spark.moe_front.reference import MuseSparkMoeFrontReference

__all__ = ["CONTRACTS", "MUSE_SPARK_MOE_FRONT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))

MUSE_SPARK_MOE_FRONT = OpContract(
    contract_id="muse_spark_moe_front@1.0",
    description=(
        "Every rank of the tensor-parallel group calls the op once, with the same values. pooled = bf16(x @ "
        "pool_weight.T). score = sigmoid(float32(x) @ router_weight.T); a row's topk_ids are the topk experts of "
        "score + expert_bias, largest first, a tie to the lower expert; its topk_weights are those experts' scores "
        "(without the bias) divided by (their sum + division_eps), times route_scale (vLLM's router GEMM, pooler and "
        "MuseSparkRouter). Every output is the same on every rank."
    ),
    op_type="moe_front",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 65536, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
        "model_dim": axis("The pooled width: the experts' hidden size.", 128, 16384, multiple_of=128),
        "n_experts": axis("The routed experts of the group.", 8, 1024, multiple_of=8),
        "topk": axis("Routes per row.", 1, 32),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
    },
    constraints=("topk <= n_experts", "model_dim % tp_size == 0", "n_experts % tp_size == 0"),
    inputs={
        "x": TensorSpec(
            description="The hidden rows after the pre-FFN norm, the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            shared=True,
        ),
        "router_weight": TensorSpec(
            description="The router, whole, with its output multiplier folded in, as every rank holds it in vLLM.",
            shape=("n_experts", "hidden_size"),
            dtype=_FP32,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
            shared=True,
        ),
        "expert_bias": TensorSpec(
            description="Added to the scores for the selection only.",
            shape=("n_experts",),
            dtype=_FP32,
            distribution=FiniteDistribution(),
            lifetime="weight",
            shared=True,
        ),
        "pool_weight": TensorSpec(
            description="The pooler, whole, as every rank holds it in vLLM.",
            shape=("model_dim", "hidden_size"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
            shared=True,
        ),
        "division_eps": ScalarSpec(
            description="Added to the sum of a row's scores before the division.",
            dtype=DType.FLOAT32,
            interval=(0.0, 1e-3),
            default=1e-15,
        ),
        "route_scale": ScalarSpec(
            description="Multiplies the normalized scores.",
            dtype=DType.FLOAT32,
            interval=(1e-3, 1e3),
            default=1.0,
        ),
    },
    outputs={
        "pooled": TensorSpec(
            description="The pooled rows, not yet normalized, bitwise the same on every rank.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(same_as_tensor="x"),
            error_bounds=GEMM_BF16_SNR,
        ),
        "topk_weights": TensorSpec(
            description="Each route's weight, largest biased score first.",
            shape=("n_tokens", "topk"),
            dtype=_FP32,
            # the weights of the experts the kernel picked (the reference's check: a kernel's logits round apart
            # from the reference's, which may swap two experts whose biased scores are one rounding apart)
            error_bounds=tolerance(DType.FLOAT32),
        ),
        "topk_ids": TensorSpec(
            description="Each row's routed experts, largest biased score first: global ids.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MuseSparkMoeFrontReference(),
    baseline=MuseSparkMoeFrontBaseline(),
)

CONTRACTS = (MUSE_SPARK_MOE_FRONT,)

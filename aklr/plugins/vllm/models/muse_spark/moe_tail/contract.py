# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's MoE tail as vLLM runs it on ROCm under expert parallelism, from the experts' per-route outputs to
the layer's MoE output (``MuseSparkMoE.forward`` after its experts, ``models/muse_spark/amd/model.py``).

Each rank holds the outputs of the routes to its own experts (zeros for the others'). vLLM finalizes them on the rank
(``MuseSparkTopKWeightAndReduce.apply``: the post-expert RMSNorm of each route, weight first, times the route's
router weight, summed over the routes, one Triton kernel), all-reduces the pooled rows over the group
(``MoERunner._maybe_reduce_final_output``), and projects them back to the hidden size with the unpooler, which every
rank holds whole (``MuseSparkMoE.unpooler``): three launches and a collective, and every rank reads the whole
unpooler. The op is those three as vLLM calls them: the unpooler stays the weight vLLM holds, of which a kernel may
read its rank's rows alone."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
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
from aklr.plugins.vllm.models.muse_spark.moe_tail.baseline import MuseSparkMoeTailBaseline
from aklr.plugins.vllm.models.muse_spark.moe_tail.reference import MuseSparkMoeTailReference

__all__ = ["CONTRACTS", "MUSE_SPARK_MOE_TAIL"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()

MUSE_SPARK_MOE_TAIL = OpContract(
    contract_id="muse_spark_moe_tail@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own routed. With g = norm_weight + "
        "gain_center and y = routed_r * g: p_r = bf16(sum over the routes k of topk_weights[:, k] * y[:, k] * "
        "rsqrt(mean(y[:, k]**2) + eps)), the mean over the pooled axis (vLLM's finalize: the post-expert RMSNorm, "
        "weight first, the route weights and the sum); pooled = bf16(sum over ranks of p_r) (its all-reduce); "
        "out = bf16(pooled @ up_weight.T) (its unpooler), the same on every rank. The sums over routes and over "
        "ranks are in float32 before their bf16 rounding."
    ),
    op_type="moe_tail",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 65536, is_var=True),
        "topk": axis("Routes per row.", 1, 32),
        "model_dim": axis("The pooled width: the experts' hidden size.", 128, 16384, multiple_of=128),
        "hidden_size": axis("Width of the model's hidden rows.", 256, 16384, multiple_of=256),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 8, 1, 2, 4, default=8, param_name="tp_size", abbrev="tp"
        ),
    },
    constraints=("hidden_size % tp_size == 0", "model_dim % tp_size == 0"),
    inputs={
        "routed": TensorSpec(
            description="Each route's expert output on this rank, unweighted (vLLM's route output): zeros for the "
            "routes to other ranks' experts.",
            shape=("n_tokens", "topk", "model_dim"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "topk_weights": TensorSpec(
            description="Each route's router weight, the same on every rank.",
            shape=("n_tokens", "topk"),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=_FINITE,
            shared=True,
        ),
        "norm_weight": TensorSpec(
            description="The post-expert RMSNorm's gain, before gain_center is added; applied before the norm.",
            shape=("model_dim",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
            shared=True,
        ),
        "up_weight": TensorSpec(
            description="The unpooler, whole, as every rank holds it in vLLM.",
            shape=("hidden_size", "model_dim"),
            dtype=_BF16,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
            shared=True,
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
            description="The layer's MoE output, bitwise the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(same_as_tensor="routed", param_name="out_dtype"),
            # a kernel may round a pooled element apart from the reference's at a tie of its bf16 rounding (the
            # routes' and the ranks' sums in another order), which the unpooler carries into a whole column of out:
            # the GEMM's common SQNR bound (bf16) holds that whatever the rows' size
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MuseSparkMoeTailReference(),
    baseline=MuseSparkMoeTailBaseline(),
)

CONTRACTS = (MUSE_SPARK_MOE_TAIL,)

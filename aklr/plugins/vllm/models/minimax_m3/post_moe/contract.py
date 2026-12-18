# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's all-reduce after a decode step's MoE with the next layer's input norm, as vLLM 0.35 runs it on ROCm:
the MoE's partial output all-reduced over the TP group (``tensor_model_parallel_all_reduce``, from the decode glue's
``DecodeGlue._post_moe``), then the next layer's residual add, Gemma RMSNorm and MXFP8 quant of the attention's
input (``gemma_fused_add_rmsnorm_mxfp8``, the next ``MiniMaxM3DecoderLayer.forward``): a collective and a launch,
which vLLM's glue runs as one launch where aiter has ``fused_all_reduce_rmsnorm_mxfp8``."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound, ToleranceBound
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
    derived_axis,
)
from aklr.plugins.vllm.models.minimax_m3.post_moe.baseline import MinimaxM3PostMoeNormBaseline
from aklr.plugins.vllm.models.minimax_m3.post_moe.reference import MinimaxM3PostMoeNormReference

__all__ = ["CONTRACTS", "MINIMAX_M3_POST_MOE_NORM"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
# one bf16 rounding of the residual's sum apart: the reference sums the ranks in rank order as the kernel does
BF16_STEP = ToleranceBound(absolute_tolerance=2.0**-24, relative_tolerance=2.0**-7)
# the MXFP8 rows decoded with their scales against the bf16 normed rows: E4M3's rounding alone
MX_VALUES_SNR = SqnrBound(min_sqnr_db=25.0)

MINIMAX_M3_POST_MOE_NORM = OpContract(
    contract_id="minimax_m3_post_moe_norm@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own moe_out. h = bf16(sum over ranks "
        "of moe_out_r), the sums in float32 in rank order; s = h + residual in float32; residual_out = bf16(s); y = "
        "bf16(s * rsqrt(mean(s**2) + eps) * (1 + norm_weight)), the mean over the hidden axis (Gemma's RMSNorm); "
        "x_q, x_scale = y in MXFP8: per group of 32 values an E8M0 scale 2**(e - 8), e the exponent of the group's "
        "largest magnitude rounded up from 1.75 x 2**e, and the values divided by it in E4M3. The same on every rank."
    ),
    op_type="post_moe",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 512, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 64, 8192, multiple_of=64),
        "scale_columns": derived_axis("The MXFP8 scales a row: one a 32 values.", "hidden_size // 32"),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 1, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
    },
    inputs={
        "moe_out": TensorSpec(
            description="This rank's partial MoE output (the routed experts and the shared expert, before the "
            "all-reduce).",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": TensorSpec(
            description="The residual after the layer's attention, the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
            shared=True,
        ),
        "norm_weight": TensorSpec(
            description="The next layer's input norm weight (Gemma: 1 + weight scales the rows).",
            shape=("hidden_size",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
            shared=True,
        ),
        "eps": ScalarSpec(
            description="The norm's epsilon.", dtype=DType.FLOAT32, interval=(1e-12, 1e-3), default=1e-6
        ),
    },
    outputs={
        "x_q": TensorSpec(
            description="The next layer's attention input in MXFP8: E4M3 values, every row on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=MX_VALUES_SNR,
        ),
        "x_scale": TensorSpec(
            description="x_q's E8M0 scales, one a 32 values (a group whose largest value sits at the rounding "
            "point may be a step apart).",
            shape=("n_tokens", "scale_columns"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
        "residual_out": TensorSpec(
            description="The residual after the MoE, bf16(s), every row on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=BF16_STEP,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MinimaxM3PostMoeNormReference(),
    baseline=MinimaxM3PostMoeNormBaseline(),
)

CONTRACTS = (MINIMAX_M3_POST_MOE_NORM,)

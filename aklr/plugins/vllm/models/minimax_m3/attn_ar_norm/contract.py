# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's all-reduce after a decode step's attention with the post-attention norm, as vLLM 0.35 runs it on ROCm
at more rows than its decode glue takes (c48's 384): the attention's o_proj partial all-reduced over the TP group,
then the residual add, the post-attention Gemma RMSNorm and its MXFP8 quant, the bf16 normed rows kept for the MoE's
router and routed experts (``allreduce_gemma_rms_norm_mxfp8`` with ``return_normed``, from
``MiniMaxM3DecoderLayer.forward``): aiter's custom all-reduce and ``gemma_fused_add_rmsnorm_mxfp8_and_bf16``, a
collective and a launch."""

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
from aklr.plugins.vllm.models.minimax_m3.attn_ar_norm.baseline import MinimaxM3AttnArNormBaseline
from aklr.plugins.vllm.models.minimax_m3.attn_ar_norm.reference import MinimaxM3AttnArNormReference

__all__ = ["CONTRACTS", "MINIMAX_M3_ATTN_AR_NORM"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FINITE = FiniteDistribution()
# one bf16 rounding apart: the reference sums the ranks in rank order as the kernel does
BF16_STEP = ToleranceBound(absolute_tolerance=2.0**-24, relative_tolerance=2.0**-7)
# the MXFP8 rows decoded with their scales against the bf16 normed rows: E4M3's rounding alone
MX_VALUES_SNR = SqnrBound(min_sqnr_db=25.0)

MINIMAX_M3_ATTN_AR_NORM = OpContract(
    contract_id="minimax_m3_attn_ar_norm@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with its own hidden_states. h = bf16(sum over "
        "ranks of hidden_states_r), the sums in float32 in rank order; s = h + residual in float32; residual_out = "
        "bf16(s); normed = bf16(s * rsqrt(mean(s**2) + eps) * (1 + norm_weight)), the mean over the hidden axis "
        "(Gemma's RMSNorm); x_q, x_scale = normed in MXFP8: per group of 32 values an E8M0 scale 2**(e - 8), e the "
        "exponent of the group's largest magnitude rounded up from 1.75 x 2**e, and the values divided by it in "
        "E4M3. The same on every rank."
    ),
    op_type="attn_ar_norm",
    axes={
        # to 256 rows vLLM's decode glue takes the step, and minimax_m3_glue_front with it
        "n_tokens": axis("Rows of the step, the same on every rank.", 257, 512, is_var=True),
        "hidden_size": axis("Width of the model's hidden rows.", 64, 8192, multiple_of=64),
        "scale_columns": derived_axis("The MXFP8 scales a row: one a 32 values.", "hidden_size // 32"),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 1, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
    },
    inputs={
        "hidden_states": TensorSpec(
            description="This rank's partial attention output (o_proj's, before the all-reduce).",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": TensorSpec(
            description="The residual before the layer's attention, the same on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
            shared=True,
        ),
        "norm_weight": TensorSpec(
            description="The layer's post-attention norm weight (Gemma: 1 + weight scales the rows).",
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
            description="The MoE's input in MXFP8 (the shared expert's): E4M3 values, every row on every rank.",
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
        "normed": TensorSpec(
            description="The normed rows before their quant, bf16 (the router's and the routed experts' input), every "
            "row on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=BF16_STEP,
        ),
        "residual_out": TensorSpec(
            description="The residual after the attention, bf16(s), every row on every rank.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=BF16_STEP,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=MinimaxM3AttnArNormReference(),
    baseline=MinimaxM3AttnArNormBaseline(),
)

CONTRACTS = (MINIMAX_M3_ATTN_AR_NORM,)

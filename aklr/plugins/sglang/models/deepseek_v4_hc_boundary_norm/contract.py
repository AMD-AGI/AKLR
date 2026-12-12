# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4's mHC sublayer boundary at decode rows with the norm that follows it, as sglang runs the pair on HIP
when the norm feeds MXFP8 operands: ``hc_boundary_fused_deferred`` (the pending hc_post of the sublayer output onto
the residual copies, the collapse by the previous pre, the split-K mixing statistics) and ``rmsnorm_with_sinkhorn``
with ``emit_fp8`` (the statistics' reduce + sinkhorn into pre / post / comb, and the RMSNorm of the collapse with its
per-32 fp8 e4m3 + ue8m0 quantization), ``kernels/ops/layernorm/mhc_boundary_hip.py``. One op for the pair: the
statistics between the two launches are the kernel's own scratch, in whatever layout it chooses."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, SqnrBound, ToleranceBound
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.baseline import HcBoundaryNormBaseline
from aklr.plugins.sglang.models.deepseek_v4_hc_boundary_norm.reference import HcBoundaryNormReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_HC_BOUNDARY_NORM_MXFP8"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
# one bf16 rounding apart: two correct kernels may contract a multiply-add or sum in another fp32 order
_BF16_ROUNDING = ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=1e-2)
# float32 against the float64 reference through the mixing dot over hc_mult * hidden_size columns, the
# rsqrt, the sigmoids and the sinkhorn's normalisations
_COEFFICIENTS = ToleranceBound(absolute_tolerance=1e-3, relative_tolerance=1e-3)
_FLOAT32_LARGEST = 3.4028234663852886e38

DEEPSEEK_V4_HC_BOUNDARY_NORM_MXFP8 = OpContract(
    contract_id="deepseek_v4_hc_boundary_norm_mxfp8@1.0",
    description=(
        "residual_out[:, k] = post[k] * x + sum_j comb[j, k] * residual[:, j] (fp32, multiplies and adds in that "
        "order), rounded to bf16; y = sum_k pre_prev[k] * residual_out[:, k] (fp32, copy order), rounded to bf16; "
        "mix = residual_out flattened @ hc_fn^T, sq = sum of residual_out**2 over hc_mult * hidden_size columns, "
        "r = 1 / sqrt(sq / (hc_mult * hidden_size) + rms_eps); pre_out = sigmoid(mix[:, :hc] r hc_scale[0] + "
        "hc_base[:hc]) + 1e-6; post_out = 2 sigmoid(mix[:, hc:2hc] r hc_scale[1] + hc_base[hc:2hc]); comb_out = the "
        "row softmax of (mix[:, 2hc:] r hc_scale[2] + hc_base[2hc:]) as [hc, hc], + 1e-6, over its column sums + "
        "1e-6, then sinkhorn_iters - 1 times its row sums + 1e-6, then its column sums + 1e-6, divide it (fp32; "
        "1e-6 is DeepSeek-V4's hc_eps); norm = y / sqrt(mean(y**2) + norm_eps) * norm_weight, rounded to bf16; each "
        "32 consecutive columns of norm quantized to fp8 e4m3 by the smallest power of two >= their amax / 448 "
        "(amax floored at 1e-10, exponent clamped to [1, 254]): x_fp8 holds norm / scale, clamped to +-448, and "
        "x_scale the scale's ue8m0 exponent byte."
    ),
    op_type="deepseek_v4_hc_boundary_norm",
    axes={
        "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
        "hc_mult": axis("Residual copies: 4.", 4, 4),
        "hidden_size": axis("Hidden size.", 64, 65536, multiple_of=64),
        "n_mix": axis("Mixing coefficients per row: (2 + hc_mult) * hc_mult.", 24, 24),
        "flat_size": derived_axis("Columns of hc_fn: hc_mult * hidden_size.", "hc_mult * hidden_size"),
        "n_scales": derived_axis("Scales per norm row: one per 32 columns.", "hidden_size // 32"),
    },
    attrs={
        "sinkhorn_iters": attr(
            "Sinkhorn iterations.", 20, default=20, param_name="sinkhorn_iters", abbrev="iters"
        ),
    },
    inputs={
        "x": TensorSpec(
            description="The sublayer's output rows, whose post is pending.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "residual": TensorSpec(
            description="The residual copies before the post.",
            shape=("n_tokens", "hc_mult", "hidden_size"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "post": TensorSpec(
            description="The pending post per copy.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "comb": TensorSpec(
            description="The pending comb, [j, k] mixes copy j into copy k.",
            shape=("n_tokens", "hc_mult", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "pre_prev": TensorSpec(
            description="The previous pre: each copy's collapse weight.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            distribution=_FINITE,
        ),
        "hc_fn": TensorSpec(
            description="The mixing projection, fp32.",
            shape=("n_mix", "flat_size"),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "hc_scale": TensorSpec(
            description="The scales of pre, post and comb's statistics.",
            shape=(3,),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "hc_base": TensorSpec(
            description="The biases of pre, post and comb.",
            shape=("n_mix",),
            dtype=_F32,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "norm_weight": TensorSpec(
            description="The RMSNorm's weight.",
            shape=("hidden_size",),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "rms_eps": ScalarSpec(
            description="Added to the copies' mean square (the layer's rms_norm_eps).",
            dtype=DType.FLOAT32,
            interval=(2.0**-149, _FLOAT32_LARGEST),
        ),
        "norm_eps": ScalarSpec(
            description="Added to the collapse's mean square: the norm's variance_epsilon.",
            dtype=DType.FLOAT32,
            interval=(2.0**-149, _FLOAT32_LARGEST),
        ),
    },
    outputs={
        "residual_out": TensorSpec(
            description="The residual copies after the post, bf16.",
            shape=("n_tokens", "hc_mult", "hidden_size"),
            dtype=_BF16,
            error_bounds=_BF16_ROUNDING,
        ),
        "y": TensorSpec(
            description="The collapse, bf16: the norm's input.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=_BF16_ROUNDING,
        ),
        "pre_out": TensorSpec(
            description="Each copy's collapse weight for the next boundary.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        "post_out": TensorSpec(
            description="Each copy's post weight for this sublayer's output.",
            shape=("n_tokens", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        "comb_out": TensorSpec(
            description="The copies' mix, [j, k] mixing copy j into copy k.",
            shape=("n_tokens", "hc_mult", "hc_mult"),
            dtype=_F32,
            error_bounds=_COEFFICIENTS,
        ),
        # A bf16 norm value can round to its neighbour and a group's amax can cross a power of two, which halves
        # or doubles its 32 codes: the codes' SQNR bound leaves room for that, a scale may move by one.
        "x_fp8": TensorSpec(
            description="Each norm element over its group's scale, fp8 e4m3.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=SqnrBound(min_sqnr_db=25.0),
        ),
        "x_scale": TensorSpec(
            description="The ue8m0 exponent byte of each 32 columns' scale: scale = 2**(byte - 127).",
            shape=("n_tokens", "n_scales"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
        "norm": TensorSpec(
            description="The RMSNorm of y, bf16.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=_BF16_ROUNDING,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=HcBoundaryNormReference(),
    baseline=HcBoundaryNormBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_HC_BOUNDARY_NORM_MXFP8,)

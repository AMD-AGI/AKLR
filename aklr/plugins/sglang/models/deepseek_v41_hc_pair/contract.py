# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1's mHC sublayer boundary on SGLang's HIP path, taken together with the call that reduces its
mixing statistics (``kernels/ops/layernorm/mhc_boundary_hip.py``): the pending hc_post of the sublayer output onto
the residual copies (with a pending post), the collapse of the copies by the previous pre, and the boundary's
mixing coefficients (pre, post and the sinkhorn of comb), alone (``HcCoefficients.materialize``, the FFN
boundary's before the router) or with the norm of the collapse that hosts them (``rmsnorm_with_sinkhorn``, the
attention boundary's) and its per-32 fp8 quantization, as fp8-grid bf16 values or as MXFP8 codes and scales. The
split of the statistics over the hidden columns, which sglang hands from one launch to the next, is the kernel's
own."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LogUniformDistribution,
    SqnrBound,
    ToleranceBound,
)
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
from aklr.plugins.sglang.models.deepseek_v41_hc_pair.baseline import HcPairBaseline
from aklr.plugins.sglang.models.deepseek_v41_hc_pair.reference import HcPairReference

__all__ = [
    "CONTRACTS",
    "DEEPSEEK_V41_HC_PAIR_POST_RMSNORM",
    "DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_FP8_GRID",
    "DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_MXFP8",
    "DEEPSEEK_V41_HC_PAIR_POST_SINKHORN",
    "DEEPSEEK_V41_HC_PAIR_RMSNORM",
    "DEEPSEEK_V41_HC_PAIR_RMSNORM_FP8_GRID",
    "DEEPSEEK_V41_HC_PAIR_RMSNORM_MXFP8",
    "DEEPSEEK_V41_HC_PAIR_SINKHORN",
]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_FINITE = FiniteDistribution()
_ROW_MAJOR = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})

# bf16 results: a correct kernel may round a value to its other neighbour
_BF16_ROUNDING = ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=1e-2)
# fp32 coefficients against the float64 reference: the sums over the 4 * hidden_size columns of every copy and the
# sinkhorn's normalisations round apart, in an order the kernel chooses
_COEFFICIENTS = ToleranceBound(absolute_tolerance=1e-4, relative_tolerance=1e-4)
# Two correct kernels round a bf16 norm value to its other neighbour (another rstd's last bit); that moves its
# group's fp8 code by a step, or every code of the group where the amax crosses a power of two
_FP8_CODES = SqnrBound(min_sqnr_db=25.0)

_AXES = {
    "n_tokens": axis("Rows in this call.", 1, 65536, is_var=True),
    "hc_mult": axis("Residual copies: 4.", 4, 4),
    "hidden_size": axis("Hidden size: columns of a copy, a multiple of 64.", 64, 65536, multiple_of=64),
    "n_mix": axis("Mixing statistics per row: (2 + hc_mult) * hc_mult.", 24, 24),
    "flat_size": derived_axis(
        "Columns of hc_fn: every copy's, hc_mult * hidden_size.", "hc_mult * hidden_size"
    ),
}
_ATTRS = {
    "sinkhorn_iters": attr(
        "Sinkhorn iterations.", 20, default=20, param_name="sinkhorn_iters", abbrev="iters"
    ),
}
_PENDING_POST = {
    "x": TensorSpec(
        description="The previous sublayer's output rows, its post still pending.",
        shape=("n_tokens", "hidden_size"),
        dtype=_BF16,
        distribution=_FINITE,
    ),
}
_RESIDUAL = {
    "residual": TensorSpec(
        description="The residual copies.",
        shape=("n_tokens", "hc_mult", "hidden_size"),
        dtype=_BF16,
        distribution=_FINITE,
    ),
}
_PENDING_COEFFICIENTS = {
    "pending_post": TensorSpec(
        description="The previous sublayer's post weight per copy.",
        shape=("n_tokens", "hc_mult"),
        dtype=_F32,
        distribution=_FINITE,
    ),
    "pending_comb": TensorSpec(
        description="The previous sublayer's copies' mix, [j, k] mixing copy j into copy k.",
        shape=("n_tokens", "hc_mult", "hc_mult"),
        dtype=_F32,
        distribution=_FINITE,
    ),
}
_BOUNDARY_INPUTS = {
    "pre_prev": TensorSpec(
        description="The previous pre: each copy's collapse weight.",
        shape=("n_tokens", "hc_mult"),
        dtype=_F32,
        distribution=_FINITE,
    ),
    "hc_fn": TensorSpec(
        description="The mixing projection over every copy's columns, fp32.",
        shape=("n_mix", "flat_size"),
        dtype=_F32,
        distribution=_FINITE,
        lifetime="weight",
    ),
    "hc_scale": TensorSpec(
        description="The scales of pre, post and comb's statistics.",
        shape=(3,),
        dtype=_F32,
        distribution=LogUniformDistribution(log2_lo=-4, log2_hi=0),
        lifetime="weight",
    ),
    "hc_base": TensorSpec(
        description="The biases of pre, post and comb.",
        shape=("n_mix",),
        dtype=_F32,
        distribution=_FINITE,
        lifetime="weight",
    ),
}
_NORM_INPUTS = {
    "weight": TensorSpec(
        description="The norm's weight.",
        shape=("hidden_size",),
        dtype=_BF16,
        distribution=_FINITE,
        lifetime="weight",
    ),
}
_SCALARS = {
    "rms_eps": ScalarSpec(
        description="Added to the copies' mean square.",
        dtype=DType.FLOAT32,
        interval=(0.0, 1.0),
        default=1e-6,
    ),
    "hc_eps": ScalarSpec(
        description="Added to pre and to the sinkhorn's sums.",
        dtype=DType.FLOAT32,
        interval=(0.0, 1.0),
        default=1e-6,
    ),
}
_NORM_SCALARS = {
    "eps": ScalarSpec(
        description="Added to the collapse's mean square in the norm.",
        dtype=DType.FLOAT32,
        interval=(0.0, 1.0),
        default=1e-6,
    ),
}
_RESIDUAL_OUT = {
    "residual_out": TensorSpec(
        description="The residual copies after the pending post, bf16.",
        shape=("n_tokens", "hc_mult", "hidden_size"),
        dtype=_BF16,
        error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
    ),
}
_Y = {
    "y": TensorSpec(
        description="The collapse sum_k pre_prev[k] * copy_k (fp32 in copy order), bf16: the next norm's rows.",
        shape=("n_tokens", "hidden_size"),
        dtype=_BF16,
        error_bounds=_BF16_ROUNDING,
    ),
}
_NORMED = {
    "normed": TensorSpec(
        description="The norm of the collapse, bf16.",
        shape=("n_tokens", "hidden_size"),
        dtype=_BF16,
        error_bounds=_BF16_ROUNDING,
    ),
}
_QUANT_OUTPUTS = {
    "none": {},
    "fp8_grid": {
        "fake_quantized": TensorSpec(
            description="normed on the fp8 e4m3 grid of each 32 columns' power-of-two scale, bf16.",
            shape=("n_tokens", "hidden_size"),
            dtype=_BF16,
            error_bounds=_FP8_CODES,
        ),
    },
    "mxfp8": {
        "quantized": TensorSpec(
            description="Each element of normed over its 32 columns' scale, fp8 e4m3.",
            shape=("n_tokens", "hidden_size"),
            dtype=DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            error_bounds=_FP8_CODES,
        ),
        "scales": TensorSpec(
            description="The ue8m0 exponent byte of each 32 columns' scale: scale = 2**(byte - 127).",
            shape=("n_tokens", "hidden_blocks"),
            dtype=DTypeSpec(any_of=(DType.UINT8,)),
            error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),
        ),
    },
}
_COEFFICIENT_OUTPUTS = {
    "pre": TensorSpec(
        description="The boundary's collapse weight per copy.",
        shape=("n_tokens", "hc_mult"),
        dtype=_F32,
        error_bounds=_COEFFICIENTS,
    ),
    "post": TensorSpec(
        description="The boundary's post weight per copy.",
        shape=("n_tokens", "hc_mult"),
        dtype=_F32,
        error_bounds=_COEFFICIENTS,
    ),
    "comb": TensorSpec(
        description="The boundary's copies' mix, [j, k] mixing copy j into copy k.",
        shape=("n_tokens", "hc_mult", "hc_mult"),
        dtype=_F32,
        error_bounds=_COEFFICIENTS,
    ),
}

_POST_MATH = (
    "residual_out[:, k] = pending_post[k] * x + sum_j pending_comb[j, k] * residual[:, j] (fp32, multiplies and "
    "adds in that order, none contracted), rounded to bf16; the copies below are residual_out's. "
)
_BOUNDARY_MATH = (
    "y = sum_k pre_prev[k] * copy_k in fp32 (copy order), rounded to bf16. The boundary's coefficients, of the "
    "copies flattened to v = [copy_0, ..., copy_{hc-1}] (flat_size columns, as hc_fn's): mix = v hc_fn^T, "
    "r = 1 / sqrt(sum v**2 / flat_size + rms_eps); pre = sigmoid(mix[:, :hc] * r * hc_scale[0] + hc_base[:hc]) + "
    "hc_eps; post = 2 * sigmoid(mix[:, hc:2hc] * r * hc_scale[1] + hc_base[hc:2hc]); c = mix[:, 2hc:] * r * "
    "hc_scale[2] + hc_base[2hc:] as [hc, hc]; comb = softmax(c) over its last axis + hc_eps, divided by its column "
    "sums + hc_eps; then sinkhorn_iters - 1 times its row sums + hc_eps, then its column sums + hc_eps, divide it. "
    "fp32."
)
_NORM_MATH = {
    "none": "normed = y * rsqrt(mean(y**2 over the row) + eps) * weight in fp32, rounded to bf16.",
    "fp8_grid": (
        "normed = y * rsqrt(mean(y**2 over the row) + eps) * weight in fp32, rounded to bf16; fake_quantized: each "
        "32 consecutive columns of normed rounded to the fp8 e4m3 grid of their scale, the smallest power of two "
        ">= their amax / 448 (amax floored at 1e-10, exponent clamped to [1, 254]), codes clamped to +-448, as bf16."
    ),
    "mxfp8": (
        "normed = y * rsqrt(mean(y**2 over the row) + eps) * weight in fp32, rounded to bf16; each 32 consecutive "
        "columns of normed quantized to fp8 e4m3 by the smallest power of two >= their amax / 448 (amax floored at "
        "1e-10, exponent clamped to [1, 254]): quantized holds normed / scale, clamped to +-448, and scales the "
        "scale's ue8m0 exponent byte."
    ),
}


def _pair(norm: str | None, has_post: bool) -> OpContract:
    """The boundary, with the pending post or without, and its coefficients alone (``norm`` None, y out) or with
    the norm of its collapse (``norm`` its quantization; y is the norm's alone)."""
    name = "deepseek_v41_hc_pair" + ("_post" if has_post else "")
    axes = dict(_AXES)
    if norm is None:
        name += "_sinkhorn"
        second = {"outputs": _Y, "inputs": {}, "scalars": {}, "math": ""}
    else:
        name += "_rmsnorm" + ("" if norm == "none" else f"_{norm}")
        second = {
            "outputs": {**_NORMED, **_QUANT_OUTPUTS[norm]},
            "inputs": _NORM_INPUTS,
            "scalars": _NORM_SCALARS,
            "math": " " + _NORM_MATH[norm],
        }
        if norm == "mxfp8":
            axes["hidden_blocks"] = derived_axis("Scales per row: one per 32 columns.", "hidden_size // 32")
    return OpContract(
        contract_id=f"{name}@1.0",
        description=(_POST_MATH if has_post else "") + _BOUNDARY_MATH + second["math"],
        op_type="deepseek_v41_hc_pair",
        axes=axes,
        attrs=_ATTRS,
        inputs={
            **(_PENDING_POST if has_post else {}),
            **_RESIDUAL,
            **(_PENDING_COEFFICIENTS if has_post else {}),
            **_BOUNDARY_INPUTS,
            **second["inputs"],
            **_SCALARS,
            **second["scalars"],
        },
        outputs={
            **(_RESIDUAL_OUT if has_post else {}),
            **second["outputs"],
            **_COEFFICIENT_OUTPUTS,
        },
        layout_variants=_ROW_MAJOR,
        reference=HcPairReference(norm),
        baseline=HcPairBaseline(norm),
    )


DEEPSEEK_V41_HC_PAIR_SINKHORN = _pair(None, False)
DEEPSEEK_V41_HC_PAIR_POST_SINKHORN = _pair(None, True)
DEEPSEEK_V41_HC_PAIR_RMSNORM = _pair("none", False)
DEEPSEEK_V41_HC_PAIR_POST_RMSNORM = _pair("none", True)
DEEPSEEK_V41_HC_PAIR_RMSNORM_FP8_GRID = _pair("fp8_grid", False)
DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_FP8_GRID = _pair("fp8_grid", True)
DEEPSEEK_V41_HC_PAIR_RMSNORM_MXFP8 = _pair("mxfp8", False)
DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_MXFP8 = _pair("mxfp8", True)

CONTRACTS = (
    DEEPSEEK_V41_HC_PAIR_SINKHORN,
    DEEPSEEK_V41_HC_PAIR_POST_SINKHORN,
    DEEPSEEK_V41_HC_PAIR_RMSNORM,
    DEEPSEEK_V41_HC_PAIR_POST_RMSNORM,
    DEEPSEEK_V41_HC_PAIR_RMSNORM_FP8_GRID,
    DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_FP8_GRID,
    DEEPSEEK_V41_HC_PAIR_RMSNORM_MXFP8,
    DEEPSEEK_V41_HC_PAIR_POST_RMSNORM_MXFP8,
)

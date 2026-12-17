# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's attention boundary and MoE router on one rank, from the all-reduced attention output: the
post-attention RMSNorm, the gated residual mix and the FFN input RMSNorm (vLLM's ``residual_norm``
without a shared term), that input's MXFP8 rows, the gate GEMM and the sigmoid + correction bias
top-8 (vLLM's ``GateLinear`` and its biased top-k router on ROCm), as one call.

vLLM runs it as seven launches at the decode rows its ``amd_kernels`` routes leave to the stock
path (more than ``ROUTER_MAX_ROWS``, 288: c48's 336): the Triton boundary, the gate GEMM and its
split-K reduction, AITER's biased top-k, the routed scaling, a copy and the padding mask; the
routed experts then quantize the bf16 rows in their sort launch. The outputs are what the
``moe_experts`` route takes from ``moe_router`` at fewer rows: the MXFP8 rows, the top-8 weights
and global ids."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    LogUniformDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.ergo.boundary_router.baseline import ErgoBoundaryRouterBaseline
from aklr.plugins.vllm.models.ergo.boundary_router.reference import ErgoBoundaryRouterReference

__all__ = ["CONTRACTS", "ERGO_BOUNDARY_ROUTER"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_U8 = DTypeSpec(any_of=(DType.UINT8,))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0.0, relative_tolerance=0.0)
# an RMSNorm's weight: about [0.5, 1.5]
_NORM_WEIGHT = LogUniformDistribution(log2_lo="-1", log2_hi="0.58")
# sigmoid(s) and sqrt(1 - sigmoid(s)**2): in (0, 1)
_COEFFICIENT = LogUniformDistribution(log2_lo="-3", log2_hi="0")


def _tensor(description, shape, dtype, distribution=_FINITE, *, weight=False, **kwargs):
    return TensorSpec(
        description=description,
        shape=shape,
        dtype=dtype,
        distribution=distribution,
        lifetime="weight" if weight else "per_call",
        **kwargs,
    )


def _output(description, shape, dtype, bound):
    return TensorSpec(description=description, shape=shape, dtype=dtype, error_bounds=bound)


ERGO_BOUNDARY_ROUTER = OpContract(
    contract_id="ergo_boundary_router@1.0",
    description=(
        "Per row, in float32: b = branch * rsqrt(mean(branch**2) + eps) * post_weight; residual_out = "
        "branch_coef * b + residual_coef * residual; ffn_input = bf16(residual_out * "
        "rsqrt(mean(residual_out**2) + eps) * next_weight). codes, scales: ffn_input in MXFP8, e4m3 "
        "codes and an e8m0 scale per 32 columns, the exponent of ceil_pow2(amax / 448), at least 1 "
        "(amd_kernels' quantize_mxfp8 of ffn_input, bit for bit). logits = ffn_input @ gate_weight^T "
        "summed in float32; s = sigmoid(logits); the 8 largest s + router_bias win, slots by that "
        "choice descending, equal choices by the lower expert; topk_weights = s of the winners divided "
        "by their sum in slot order, times routed_scaling_factor; topk_ids = their expert ids, every "
        "slot -1 on a row is_padding marks (its weights unspecified)."
    ),
    op_type="boundary_router",
    axes={
        "n_rows": axis("Rows in this call: the step's tokens.", 1, 4096, is_var=True),
        "hidden": axis("Hidden size.", 256, 16384, multiple_of=256),
        "n_experts": axis("Routed experts: the gate's rows.", 16, 1024, multiple_of=16),
        "n_scales": axis("MXFP8 scales a row: hidden / 32.", 8, 512),
        "topk": axis("Experts a token takes.", 1, 32),
    },
    constraints=("n_scales * 32 == hidden", "topk <= n_experts"),
    inputs={
        "branch": _tensor(
            "The attention's output, all-reduced over the TP group.", ("n_rows", "hidden"), _BF16
        ),
        "residual": _tensor("The fp32 residual stream entering the boundary.", ("n_rows", "hidden"), _FP32),
        "post_weight": _tensor(
            "post_attention_norm's weight.", ("hidden",), _FP32, _NORM_WEIGHT, weight=True
        ),
        "branch_coef": _tensor(
            "The gated residual's branch coefficient, sigmoid(scale).",
            ("hidden",),
            _FP32,
            _COEFFICIENT,
            weight=True,
        ),
        "residual_coef": _tensor(
            "The gated residual's residual coefficient, sqrt(1 - sigmoid(scale)**2).",
            ("hidden",),
            _FP32,
            _COEFFICIENT,
            weight=True,
        ),
        "next_weight": _tensor("ffn_norm's weight.", ("hidden",), _FP32, _NORM_WEIGHT, weight=True),
        "gate_weight": _tensor(
            "The router's gate, row-major.",
            ("n_experts", "hidden"),
            _BF16,
            LecunNormalDistribution(fan_in="hidden"),
            weight=True,
        ),
        "router_bias": _tensor(
            "The correction bias: added to the scores to pick experts, never weighs them.",
            ("n_experts",),
            _FP32,
            LecunNormalDistribution(fan_in="3 * n_experts"),
            weight=True,
        ),
        "is_padding": _tensor(
            "Rows that are CUDA graph padding (vLLM's MoE padding mask).",
            ("n_rows",),
            DTypeSpec(any_of=(DType.BOOL,)),
        ),
        "eps": ScalarSpec(
            description="Added to both mean squares (Ergo: 1e-12).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1e-5),
            default=1e-12,
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies the renormalized weights (Ergo: 2 sqrt(2)).",
            dtype=DType.FLOAT32,
            interval=(0.0, 1024.0),
            default=2.8284271247461903,
        ),
    },
    outputs={
        # float32 sums in the kernel's order against the reference's float64: a few float32 ulps of the row's scale
        "residual_out": _output(
            "The new fp32 residual stream.",
            ("n_rows", "hidden"),
            _FP32,
            ToleranceBound(absolute_tolerance=1e-5, relative_tolerance=1e-5),
        ),
        # bf16 rounding of a float32 value the kernel computes in its own order: one bf16 step at a tie
        "ffn_input": _output(
            "The FFN's input, the shared expert's rows.",
            ("n_rows", "hidden"),
            _BF16,
            ToleranceBound(absolute_tolerance=1e-6, relative_tolerance=2**-7),
        ),
        # the check compares the rest itself: codes and scales against the MXFP8 of the kernel's own
        # ffn_input, the ids as sets where a row's 8th and 9th choices are apart, the weights by expert
        "codes": _output("ffn_input's e4m3 codes (uint8).", ("n_rows", "hidden"), _U8, _EXACT),
        "scales": _output(
            "ffn_input's e8m0 scale a 32 columns (uint8).", ("n_rows", "n_scales"), _U8, _EXACT
        ),
        "topk_weights": _output(
            "The winners' renormalized, scaled scores.",
            ("n_rows", "topk"),
            _FP32,
            ToleranceBound(absolute_tolerance=0.0, relative_tolerance=2e-4),
        ),
        "topk_ids": _output(
            "The winners' expert ids, -1 on padding rows.",
            ("n_rows", "topk"),
            DTypeSpec(any_of=(DType.INT32,)),
            _EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    # bounded: the norms' and the gate's sums are in the kernel's order; the check reads every output
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=ErgoBoundaryRouterReference(),
    baseline=ErgoBoundaryRouterBaseline(),
)

CONTRACTS = (ERGO_BOUNDARY_ROUTER,)

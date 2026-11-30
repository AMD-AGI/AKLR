# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated hyper-connection residual of Qwen3.8-Flash-Next (sglang ``srt/layers/hyperconnection.py``).

The residual carries hc_count streams of hidden_size side by side. Each sublayer reads its input
as the gated mix of the normalized streams (``hc_mix``) and writes its output back into every
stream with a gate computed from those same normalized streams; the write-back is fused here with
the next sublayer's per-stream Gemma RMSNorm (``hc_combine_norm``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    GEMM_BF16_SNR,
    DType,
    FiniteDistribution,
    LecunNormalDistribution,
    ToleranceBound,
    tolerance,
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
from aklr.plugins.sglang.layers.hyperconnection.baseline import HcCombineNormBaseline, HcMixBaseline
from aklr.plugins.sglang.layers.hyperconnection.reference import HcCombineNormReference, HcMixReference

__all__ = ["CONTRACTS", "HC_COMBINE_NORM", "HC_COMBINE_NORM_PREFILL", "HC_MIX", "HC_MIX_PREFILL"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_SAME_AS_X = DTypeSpec(same_as_tensor="x")
_SAME_AS_RESIDUAL = DTypeSpec(same_as_tensor="residual")
_STREAMS = ("n_tokens", "streams_width")
_AXES = {
    "n_tokens": axis("Tokens.", 1, 16384, is_var=True),
    "streams_width": axis("The hc_count streams side by side.", 1024, 32768, multiple_of=1024),
    "hidden_size": derived_axis("Width of one stream.", "streams_width // 4"),
}
_HC_COUNT = {
    "hc_count": attr("Residual streams.", 4, default=4, param_name="hc_count", abbrev="hc"),
}
_LAYOUTS = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})

HC_MIX = OpContract(
    contract_id="hc_mix@1.0",
    description=(
        "x holds the normalized streams [n_tokens, hc_count * hidden_size], stream s at columns "
        "s * hidden_size onward. gate = silu((x @ w_down.T) / hc_count) @ w_up.T; out[:, j] = "
        "mean over s of sigmoid(gate[:, s * hidden_size + j]) * x[:, s * hidden_size + j]."
    ),
    op_type="hyperconnection",
    axes={**_AXES, "lowrank": axis("Width of the gate's low-rank projection.", 32, 2048, multiple_of=32)},
    attrs=_HC_COUNT,
    inputs={
        "x": TensorSpec(
            description="The normalized streams the sublayer reads.",
            shape=_STREAMS,
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "w_down": TensorSpec(
            description="The gate's down projection, as nn.Linear holds it.",
            shape=("lowrank", "streams_width"),
            dtype=_SAME_AS_X,
            distribution=LecunNormalDistribution(fan_in="streams_width"),
            lifetime="weight",
        ),
        "w_up": TensorSpec(
            description="The gate's up projection, as nn.Linear holds it.",
            shape=("streams_width", "lowrank"),
            dtype=_SAME_AS_X,
            distribution=LecunNormalDistribution(fan_in="lowrank"),
            lifetime="weight",
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The sublayer's input: the gated mean of the streams.",
            shape=("n_tokens", "hidden_size"),
            dtype=_SAME_AS_X,
            error_bounds=GEMM_BF16_SNR,
        )
    },
    layout_variants=_LAYOUTS,
    reference=HcMixReference(),
    baseline=HcMixBaseline(),
)

HC_COMBINE_NORM = OpContract(
    contract_id="hc_combine_norm@1.0",
    description=(
        "g[s] = 2 * sigmoid((x_normed . w_inject[s]) / hc_count) per token; residual_out[:, s] = "
        "residual[:, s] + block_output * g[s], rounded to the residual's dtype; normed_out[:, s] = "
        "residual_out[:, s] * rsqrt(mean(residual_out[:, s] ** 2) + eps) * (1 + norm_weight[s]), "
        "each stream s its own group of hidden_size columns."
    ),
    op_type="hyperconnection",
    axes={**_AXES, "inject_rows": derived_axis("w_inject's rows: one per stream.", "4")},
    attrs=_HC_COUNT,
    inputs={
        "residual": TensorSpec(
            description="The streams before this sublayer's write-back.",
            shape=_STREAMS,
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "block_output": TensorSpec(
            description="The sublayer's output.",
            shape=("n_tokens", "hidden_size"),
            dtype=_SAME_AS_RESIDUAL,
            distribution=FiniteDistribution(),
        ),
        "x_normed": TensorSpec(
            description="The normalized streams this sublayer read.",
            shape=_STREAMS,
            dtype=_SAME_AS_RESIDUAL,
            distribution=FiniteDistribution(),
        ),
        "w_inject": TensorSpec(
            description="The injection gate's projection, as nn.Linear holds it.",
            shape=("inject_rows", "streams_width"),
            dtype=_SAME_AS_RESIDUAL,
            distribution=LecunNormalDistribution(fan_in="streams_width"),
            lifetime="weight",
        ),
        "norm_weight": TensorSpec(
            description="The next sublayer's grouped Gemma RMSNorm weight (scales by 1 + weight).",
            shape=("streams_width",),
            dtype=_SAME_AS_RESIDUAL,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "eps": ScalarSpec(
            description="Added to each stream's mean square.",
            dtype=DType.FLOAT32,
            interval=(2.0**-149, _FLOAT32_LARGEST),
            default=1e-6,
        ),
    },
    outputs={
        "residual_out": TensorSpec(
            description="The streams after the write-back.",
            shape=_STREAMS,
            dtype=_SAME_AS_RESIDUAL,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        "normed_out": TensorSpec(
            description="residual_out normalized for the next sublayer's read.",
            shape=_STREAMS,
            dtype=_SAME_AS_RESIDUAL,
            # normed_out scales the BF16 residual_out: a residual_out that rounds one ulp (2**-7 relative)
            # the other way from the reference's, which its own bound allows, carries over, on top of
            # normed_out's own rounding
            error_bounds=ToleranceBound(absolute_tolerance=1e-2, relative_tolerance=2**-6),
        ),
    },
    layout_variants=_LAYOUTS,
    reference=HcCombineNormReference(),
    baseline=HcCombineNormBaseline(),
)


# Prefill chunks come in any token count, so one measured schema serves them all: the same ops with
# n_tokens any_size, past the per-M decode schemas (up to 256 tokens); the mix's tiled GEMMs from 2048 tokens on.
def _prefill_tokens(lo):
    return {
        "n_tokens": axis(
            "Tokens of a prefill chunk; one schema serves every count.", lo, 16384, is_var=True, any_size=True
        )
    }


HC_MIX_PREFILL = HC_MIX.model_copy(
    update={"contract_id": "hc_mix_prefill@1.0", "axes": {**HC_MIX.axes, **_prefill_tokens(2048)}}
)
HC_COMBINE_NORM_PREFILL = HC_COMBINE_NORM.model_copy(
    update={
        "contract_id": "hc_combine_norm_prefill@1.0",
        "axes": {**HC_COMBINE_NORM.axes, **_prefill_tokens(257)},
    }
)

CONTRACTS = (HC_COMBINE_NORM, HC_COMBINE_NORM_PREFILL, HC_MIX, HC_MIX_PREFILL)

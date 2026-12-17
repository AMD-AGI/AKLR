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
from aklr.plugins.sglang.layers.hyperconnection.baseline import (
    HcCombineNormBaseline,
    HcCombineNormDownBaseline,
    HcCombineNormLogitsBaseline,
    HcMixBaseline,
    HcMixInjectBaseline,
    HcMixUpBaseline,
)
from aklr.plugins.sglang.layers.hyperconnection.reference import (
    HcCombineNormDownReference,
    HcCombineNormLogitsReference,
    HcCombineNormReference,
    HcMixInjectReference,
    HcMixReference,
    HcMixUpReference,
)

__all__ = [
    "CONTRACTS",
    "HC_COMBINE_NORM",
    "HC_COMBINE_NORM_DOWN",
    "HC_COMBINE_NORM_LOGITS_PREFILL",
    "HC_COMBINE_NORM_PREFILL",
    "HC_MIX",
    "HC_MIX_INJECT_PREFILL",
    "HC_MIX_PREFILL",
    "HC_MIX_UP",
]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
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
_LOWRANK = {"lowrank": axis("Width of the gate's low-rank projection.", 32, 2048, multiple_of=32)}
_INJECT_ROWS = {"inject_rows": derived_axis("w_inject's rows: one per stream.", "4")}
_LAYOUTS = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})

HC_MIX = OpContract(
    contract_id="hc_mix@1.0",
    description=(
        "x holds the normalized streams [n_tokens, hc_count * hidden_size], stream s at columns "
        "s * hidden_size onward. gate = silu((x @ w_down.T) / hc_count) @ w_up.T; out[:, j] = "
        "mean over s of sigmoid(gate[:, s * hidden_size + j]) * x[:, s * hidden_size + j]."
    ),
    op_type="hyperconnection",
    axes={**_AXES, **_LOWRANK},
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
    axes={**_AXES, **_INJECT_ROWS},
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


# Prefill chunks come in any token count, so one measured schema serves them all: the same ops with n_tokens any_size,
# past the per-M decode schemas. An any_size axis has no speedup floor per count: a schema serves every count of its
# range, so the range is the chunks the op is for (from 2048 for the mix's tiled GEMMs, from 257 for the write-back),
# up to 16384, sglang's prefill budget of a forward. Validated anew, not copied: a copy would keep what the decode op
# derived from its own axes (var_axes).
def _prefill_tokens(lo):
    return {
        "n_tokens": axis(
            "Tokens of a prefill chunk; one schema serves every count.", lo, 16384, is_var=True, any_size=True
        )
    }


def _prefill(contract, contract_id, lo, **update):
    fields = {name: getattr(contract, name) for name in OpContract.model_fields}
    return OpContract(
        **{**fields, "contract_id": contract_id, "axes": {**contract.axes, **_prefill_tokens(lo)}, **update}
    )


HC_MIX_PREFILL = _prefill(HC_MIX, "hc_mix_prefill@1.0", 2048)
HC_COMBINE_NORM_PREFILL = _prefill(HC_COMBINE_NORM, "hc_combine_norm_prefill@1.0", 257)

# A prefill chunk's mix also takes the injection logits of the write-back after its sublayer: they project the same
# normalized streams, so they ride on the mix's read of them, and the write-back reads four floats per token in place
# of the streams (hc_combine_norm_logits_prefill). The pair starts below the prefill chunks, at verify batches: from
# 96 rows it is faster than the decode ops across the boundary (hc_combine_norm_down, hc_mix_up), and the route takes
# it first there.
_LOGITS_PAIR_MIN = 96
HC_MIX_INJECT_PREFILL = OpContract(
    contract_id="hc_mix_inject_prefill@1.0",
    description=(
        "hc_mix's out, and inject_logits = (x @ w_inject.T) / hc_count in float32: the logits of the gate of the "
        "write-back after this sublayer, whose g = 2 * sigmoid(inject_logits) (hc_combine_norm_logits_prefill)."
    ),
    op_type="hyperconnection",
    axes={**_AXES, **_LOWRANK, **_INJECT_ROWS, **_prefill_tokens(_LOGITS_PAIR_MIN)},
    attrs=_HC_COUNT,
    inputs={
        "x": HC_MIX.inputs["x"],
        "w_down": HC_MIX.inputs["w_down"],
        "w_inject": TensorSpec(
            description="The write-back's injection gate projection, as nn.Linear holds it.",
            shape=("inject_rows", "streams_width"),
            dtype=_SAME_AS_X,
            distribution=LecunNormalDistribution(fan_in="streams_width"),
            lifetime="weight",
        ),
        "w_up": HC_MIX.inputs["w_up"],
    },
    outputs={
        "out": HC_MIX.outputs["out"],
        "inject_logits": TensorSpec(
            description="The write-back's gate logits, x @ w_inject.T over hc_count, one per stream.",
            shape=("n_tokens", "inject_rows"),
            dtype=_FP32,
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=_LAYOUTS,
    reference=HcMixInjectReference(),
    baseline=HcMixInjectBaseline(),
)

HC_COMBINE_NORM_LOGITS_PREFILL = OpContract(
    contract_id="hc_combine_norm_logits_prefill@1.0",
    description=(
        "hc_combine_norm given its gate's logits: g[s] = 2 * sigmoid(inject_logits[:, s]); residual_out[:, s] = "
        "residual[:, s] + block_output * g[s], rounded to the residual's dtype; normed_out[:, s] = residual_out[:, s] "
        "* rsqrt(mean(residual_out[:, s] ** 2) + eps) * (1 + norm_weight[s]), each stream s its own group of "
        "hidden_size columns."
    ),
    op_type="hyperconnection",
    axes={**_AXES, **_INJECT_ROWS, **_prefill_tokens(_LOGITS_PAIR_MIN)},
    attrs=_HC_COUNT,
    inputs={
        "residual": HC_COMBINE_NORM.inputs["residual"],
        "block_output": HC_COMBINE_NORM.inputs["block_output"],
        "inject_logits": TensorSpec(
            description="The gate's logits per token and stream, (x_normed @ w_inject.T) / hc_count.",
            shape=("n_tokens", "inject_rows"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "norm_weight": HC_COMBINE_NORM.inputs["norm_weight"],
        "eps": HC_COMBINE_NORM.inputs["eps"],
    },
    outputs=HC_COMBINE_NORM.outputs,
    layout_variants=_LAYOUTS,
    reference=HcCombineNormLogitsReference(),
    baseline=HcCombineNormLogitsBaseline(),
)


# Across a sublayer boundary: the write-back and the next sublayer's norm also take the down projection of that
# sublayer's mix, so the mix that follows only runs its up projection. Both write what the separate ops write.
HC_COMBINE_NORM_DOWN = OpContract(
    contract_id="hc_combine_norm_down@1.0",
    description=(
        "hc_combine_norm's residual_out and normed_out, and t_out = silu((normed_out @ w_down.T) / hc_count): the "
        "low-rank gate activation of the next sublayer's mix (w_down is that mix's down projection)."
    ),
    op_type="hyperconnection",
    axes={**HC_COMBINE_NORM.axes, **_LOWRANK},
    attrs=_HC_COUNT,
    inputs={
        **HC_COMBINE_NORM.inputs,
        "w_down": TensorSpec(
            description="The next sublayer's mix's down projection, as nn.Linear holds it.",
            shape=("lowrank", "streams_width"),
            dtype=_SAME_AS_RESIDUAL,
            distribution=LecunNormalDistribution(fan_in="streams_width"),
            lifetime="weight",
        ),
    },
    outputs={
        **HC_COMBINE_NORM.outputs,
        "t_out": TensorSpec(
            description="silu of normed_out's down projection over hc_count: what the next mix's up projection reads.",
            shape=("n_tokens", "lowrank"),
            dtype=_SAME_AS_RESIDUAL,
            error_bounds=GEMM_BF16_SNR,
        ),
    },
    layout_variants=_LAYOUTS,
    reference=HcCombineNormDownReference(),
    baseline=HcCombineNormDownBaseline(),
)

HC_MIX_UP = OpContract(
    contract_id="hc_mix_up@1.0",
    description=(
        "hc_mix given t = silu((x @ w_down.T) / hc_count): out[:, j] = mean over s of "
        "sigmoid((t @ w_up.T)[:, s * hidden_size + j]) * x[:, s * hidden_size + j]."
    ),
    op_type="hyperconnection",
    axes={**_AXES, **_LOWRANK},
    attrs=_HC_COUNT,
    inputs={
        "x": HC_MIX.inputs["x"],
        "t": TensorSpec(
            description="The gate's low-rank activation, silu((x @ w_down.T) / hc_count).",
            shape=("n_tokens", "lowrank"),
            dtype=_SAME_AS_X,
            distribution=FiniteDistribution(),
        ),
        "w_up": HC_MIX.inputs["w_up"],
    },
    outputs=HC_MIX.outputs,
    layout_variants=_LAYOUTS,
    reference=HcMixUpReference(),
    baseline=HcMixUpBaseline(),
)

CONTRACTS = (
    HC_COMBINE_NORM,
    HC_COMBINE_NORM_DOWN,
    HC_COMBINE_NORM_LOGITS_PREFILL,
    HC_COMBINE_NORM_PREFILL,
    HC_MIX,
    HC_MIX_INJECT_PREFILL,
    HC_MIX_PREFILL,
    HC_MIX_UP,
)

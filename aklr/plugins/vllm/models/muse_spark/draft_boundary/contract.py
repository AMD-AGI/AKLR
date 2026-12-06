# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A boundary between two sublayers of Muse Spark's DSpark draft.

The draft's backbone keeps its residual stream in float32 and computes in bf16. Between a sublayer's output
(the branch: the attention's or the feed-forward's, bf16) and the next sublayer's input, vLLM's
``MuseSparkDSparkDecoderLayer.forward`` runs the branch's post-norm, the gated add into the stream, the stream's
cast to bf16 and the next sublayer's input norm: seven launches that each read or write a row of the hidden
width. The op is that boundary as one call, with the roundings the draft was trained with."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, tolerance
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.muse_spark.draft_boundary.baseline import MuseSparkDraftBoundaryBaseline
from aklr.plugins.vllm.models.muse_spark.draft_boundary.reference import MuseSparkDraftBoundaryReference

__all__ = ["CONTRACTS", "MUSE_SPARK_DRAFT_BOUNDARY"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_WEIGHT = DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32))


def _eps(description, default):
    return ScalarSpec(description=description, dtype=DType.FLOAT32, interval=(0.0, 1.0), default=default)


def _gain(description):
    return ScalarSpec(description=description, dtype=DType.FLOAT32, interval=(0.0, 16.0), default=0.0)


MUSE_SPARK_DRAFT_BOUNDARY = OpContract(
    contract_id="muse_spark_draft_boundary@1.0",
    description=(
        "With rms(x, eps) = x * rsqrt(mean(x ** 2 over the width) + eps), every step in float32: "
        "b = float32(branch), scaled by (post_weight + post_gain) where a post_weight is passed; "
        "n = bf16(rms(b, post_eps)); stream = alpha * stream + beta * n, the two products and "
        "their sum each rounded to float32, written in place; out = bf16(rms(bf16(stream), "
        "pre_eps) * (pre_weight + pre_gain))."
    ),
    op_type="draft_boundary",
    axes={
        "n_rows": axis("Rows: the draft's positions of a step.", 1, 65536, is_var=True),
        "width": axis("Hidden width.", 16, 8192, multiple_of=16),
    },
    attrs={
        "has_post_weight": attr(
            "Whether the branch is scaled by a weight before its norm.",
            False,
            True,
            default=False,
            abbrev="post_weight",
        ),
    },
    inputs={
        "branch": TensorSpec(
            description="A sublayer's output.",
            shape=("n_rows", "width"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "stream": TensorSpec(
            description="The residual stream; the call leaves the new stream in it.",
            shape=("n_rows", "width"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
            mutable=True,
            # of the gated sum with the post-norm rounded to either neighbour where it lies between them: the
            # reference's check
            error_bounds=tolerance(DType.FLOAT32),
        ),
        "alpha": TensorSpec(
            description="The stream's coefficient of the gated add, a value a channel.",
            shape=("width",),
            dtype=_FP32,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "beta": TensorSpec(
            description="The branch's coefficient of the gated add, a value a channel.",
            shape=("width",),
            dtype=_FP32,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "pre_weight": TensorSpec(
            description="The weight of the next sublayer's input norm, applied after the norm.",
            shape=("width",),
            dtype=_WEIGHT,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "post_weight": TensorSpec(
            description="The weight of the branch's post-norm, applied before the norm.",
            shape=("width",),
            dtype=_WEIGHT,
            present_when="has_post_weight",
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "post_eps": _eps("The epsilon of the branch's post-norm.", 1e-8),
        "post_gain": _gain("Added to post_weight: the centre of a zero-centred gain."),
        "pre_eps": _eps("The epsilon of the input norm.", 1e-5),
        "pre_gain": _gain("Added to pre_weight: the centre of a zero-centred gain."),
    },
    outputs={
        "out": TensorSpec(
            description="The next sublayer's input.",
            shape=("n_rows", "width"),
            dtype=_BF16,
            # against the input norm of the stream the call left: the reference's check
            error_bounds=tolerance(DType.BFLOAT16),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MuseSparkDraftBoundaryReference(),
    baseline=MuseSparkDraftBoundaryBaseline(),
)

CONTRACTS = (MUSE_SPARK_DRAFT_BOUNDARY,)

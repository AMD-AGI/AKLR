# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's MoE tail into the next layer's attention read, at TP8 on sglang's ROCm path (srt/models/kimi_k3_amd/
moe.py _column_tail_and_next_read -> srt/layers/attn_residual_hip.gather_tail_read): each rank holds one column
slice of the next residual stream as the latent tail's projection of it; the ranks' slices make the stream, which
the next attention reads through the residual bank."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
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
    attr,
    axis,
)
from aklr.plugins.sglang.layers.attn_residual_gather.baseline import TailGatherAttnResBaseline
from aklr.plugins.sglang.layers.attn_residual_gather.reference import TailGatherAttnResReference

__all__ = ["CONTRACTS", "KIMI_K3_TAIL_GATHER_ATTN_RES"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_ROWS = ("n_tokens", "hidden_size")
_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value

KIMI_K3_TAIL_GATHER_ATTN_RES = OpContract(
    contract_id="kimi_k3_tail_gather_attn_res@1.0",
    description=(
        "Every rank q of the TP group calls the op once with its own operands. Its slice of the stream is columns "
        "slice_size q .. slice_size (q + 1) - 1: bf16((part + shared[:, those]) + prefix[:, those]), the sum in "
        "float32 rounded once; stream is every rank's slice in rank order, the same on every rank. Then the read of "
        "the stream (attn_res@1.0's with the stream as its prefix): rows = this rank's bank[:, :n_valid_rows] and "
        "the stream; each row r scores (r . score_weight) * rsqrt(mean(r**2) + score_eps); the softmax of the "
        "scores weights the rows into mix; normalized = mix * rsqrt(mean(mix**2) + norm_eps) * norm_weight. With "
        "write_bank, bank[:, n_valid_rows] = stream. Every rank calls it with the same n_tokens and attrs, at the "
        "same point."
    ),
    op_type="attn_residual_gather",
    axes={
        "n_tokens": axis("Rows of the step, the same on every rank.", 1, 384, is_var=True),
        "hidden_size": axis("Width of the residual stream.", 256, 8192, multiple_of=256),
        "slice_size": axis("A rank's columns of the stream.", 32, 1024, multiple_of=16),
        "n_bank_rows": axis("Rows the bank holds per token.", 2, 16),
    },
    attrs={
        "n_valid_rows": attr(
            "Bank rows written so far, all of which the read takes.",
            8,
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            default=8,
            param_name="n_valid_rows",
            abbrev="rows",
        ),  # fmt: skip
        "write_bank": attr(
            "Whether the stream also becomes bank row n_valid_rows.",
            False,
            True,
            default=False,
            param_name="write_bank",
            abbrev="write",
        ),
        "tp_size": attr("Ranks of the TP group.", 8, 1, default=8, param_name="tp_size", abbrev="tp"),
    },
    constraints=(
        "slice_size * tp_size == hidden_size",
        "n_valid_rows <= n_bank_rows",
        "(not write_bank) or n_valid_rows < n_bank_rows",
    ),
    inputs={
        "part": TensorSpec(
            description="This rank's projection of its slice: the latent tail's up_proj on its columns, in bf16.",
            shape=("n_tokens", "slice_size"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "shared": TensorSpec(
            description="The shared experts' output, of which this rank reads its columns.",
            shape=_ROWS,
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "prefix": TensorSpec(
            description="The running prefix, of which this rank reads its columns.",
            shape=_ROWS,
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "bank": TensorSpec(
            description="This rank's residual bank: the embedding, then each block of layers' outputs.",
            shape=("n_tokens", "n_bank_rows", "hidden_size"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "score_weight": TensorSpec(
            description="The score projection's weight times its RMSNorm's weight, float32.",
            shape=("hidden_size",),
            dtype=_FP32,
            distribution=LecunNormalDistribution(fan_in="hidden_size"),
            lifetime="weight",
        ),
        "norm_weight": TensorSpec(
            description="The read's RMSNorm weight, float32.",
            shape=("hidden_size",),
            dtype=_FP32,
            distribution=LogUniformDistribution(log2_lo="-1", log2_hi="0.58"),
            lifetime="weight",
        ),
        **{
            name: ScalarSpec(
                description=f"Added to the mean square of {what}.",
                dtype=DType.FLOAT32,
                interval=(2.0**-149, _FLOAT32_LARGEST),
                default=1e-5,
            )
            for name, what in (("score_eps", "each scored row"), ("norm_eps", "the mix"))
        },
    },
    outputs={
        "normalized": TensorSpec(
            description="The read: the normalized mix, scaled by norm_weight.",
            shape=_ROWS,
            dtype=_BF16,
            # attn_res@1.0's bound: an element of a cancelling mix carries its row's float32 rounding
            error_bounds=ToleranceBound(absolute_tolerance=2**-12, relative_tolerance=2**-7),
        ),
        "stream": TensorSpec(
            description="The stream, every rank's slice in rank order.",
            shape=_ROWS,
            dtype=_BF16,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=TailGatherAttnResReference(),
    baseline=TailGatherAttnResBaseline(),
)

CONTRACTS = (KIMI_K3_TAIL_GATHER_ATTN_RES,)

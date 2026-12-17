# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's base logits of DeepSeek-V4.1-Flash on a rank's columns of the vocabulary, from an FP8 copy of
the LM head with the draft's final norm weight in it.

vLLM's speculator takes the draft head's hidden state of every draft step (``head_hidden[sample_indices]``), the
draft's final RMSNorm, then the LM head's bf16 GEMM on the rank's columns (``logits_processor(..., skip_gather=True)``
where AKLR's Markov steps take the columns): three launches, the GEMM reading the bf16 rows at the HBM's pace. The op
is the three in one launch, on a copy of the rank's LM head rows times the norm's weight in FP8 E4M3 at a float32
scale a row, which reads half the bytes: the hidden rows go into the products as they are, the norm's 1 / rms of a
row scaling its sums at the end. Only the draft's proposals change: the target verifies with its bf16 head, and a
sampled request's draft tokens are drawn from the very logits its draft logits cache keeps."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    SqnrBound,
)
from aklr.core.contract.spec import DTypeSpec, LayoutVariant, LayoutVariantsSpec, ScalarSpec, TensorSpec, axis
from aklr.plugins.vllm.models.deepseek_v41.draft_head.baseline import DraftHeadBaseline
from aklr.plugins.vllm.models.deepseek_v41.draft_head.reference import DraftHeadReference

__all__ = ["CONTRACTS", "DEEPSEEK_V41_DRAFT_HEAD"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))


def _weight(description, shape, dtype, distribution):
    return TensorSpec(
        description=description, shape=shape, dtype=dtype, distribution=distribution, lifetime="weight"
    )


DEEPSEEK_V41_DRAFT_HEAD = OpContract(
    contract_id="deepseek_v41_draft_head@1.0",
    description=(
        "For each r: x = float32(hidden[rows[r]]); logits[r, v] = bf16(rsqrt(mean(x * x) + eps) * sum over k of "
        "x[k] * float32(weight[v, k]) * scale[v]), in float32: the draft's final RMSNorm and the LM head, on the "
        "head's rows times the norm's weight held in FP8 E4M3, each at its own float32 scale."
    ),
    op_type="draft_head",
    axes={
        "n_rows": axis("Rows: the draft steps of the step's requests.", 1, 64, is_var=True),
        # reached through rows: any size serves
        "n_tokens": axis("Rows of the draft head's hidden states.", 1, 1 << 20, is_var=True, any_size=True),
        "width": axis("Hidden width.", 256, 8192, multiple_of=256),
        "n_cols": axis("Columns of a rank: its share of the vocabulary.", 16, 1 << 24, multiple_of=16),
    },
    inputs={
        "hidden": TensorSpec(
            description="The draft head's hidden states, before the final norm.",
            shape=("n_tokens", "width"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "rows": TensorSpec(
            description="The row of hidden of each draft step (vLLM's sample_indices).",
            shape=("n_rows",),
            dtype=DTypeSpec(any_of=(DType.INT64,)),
            distribution=IntRangeDistribution(lo=0, hi="n_tokens - 1"),
        ),
        "weight": _weight(
            "This rank's LM head rows times the final norm's weight, FP8 E4M3.",
            ("n_cols", "width"),
            DTypeSpec(any_of=(DType.FLOAT8_E4M3FN,)),
            FiniteDistribution(),
        ),
        "scale": _weight(
            "Each row's float32 scale (its largest magnitude over 448).",
            ("n_cols",),
            DTypeSpec(any_of=(DType.FLOAT32,)),
            # an FP8 code of about 1 dequantizes to about 1 / sqrt(width)
            LogUniformDistribution(
                log2_lo="-1 - bit_length(width) // 2", log2_hi="1 - bit_length(width) // 2"
            ),
        ),
        "eps": ScalarSpec(
            description="Added to each row's mean square.",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, 1.0),
            default=1e-6,
        ),
    },
    outputs={
        "logits": TensorSpec(
            description="This rank's columns of the draft's base logits, a row a draft step.",
            shape=("n_rows", "n_cols"),
            dtype=_BF16,
            # the sums in another order round to the other bf16 neighbour now and then
            error_bounds=SqnrBound(min_sqnr_db=60.0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=DraftHeadReference(),
    baseline=DraftHeadBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_DRAFT_HEAD,)

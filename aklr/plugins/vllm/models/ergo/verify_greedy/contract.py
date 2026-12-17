# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's argmax of a greedy verify step of Ergo's DSpark speculation, on a vocabulary
split over the TP ranks.

vLLM gathers every verify row's whole float32 logits on every rank and its rejection sampler then
reads, for a greedy request, only each row's largest logit and its token. Here a rank keeps its
own columns: one op call leaves each row's best of them, which the ranks exchange (16 bytes a row
a rank) for the rejection sampler to verify from."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import DType, FiniteDistribution, ToleranceBound
from aklr.core.contract.spec import DTypeSpec, LayoutVariant, LayoutVariantsSpec, ScalarSpec, TensorSpec, axis
from aklr.plugins.vllm.models.ergo.verify_greedy.baseline import ErgoVerifyBestBaseline
from aklr.plugins.vllm.models.ergo.verify_greedy.reference import ErgoVerifyBestReference

__all__ = ["CONTRACTS", "ERGO_VERIFY_BEST"]

_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))

ERGO_VERIFY_BEST = OpContract(
    contract_id="ergo_verify_best@1.0",
    description=(
        "The best of each verify row on the columns [first_token, first_token + n_cols) of the "
        "vocabulary: best[r, 0] = (the row's largest logit, the lowest token id first_token + c "
        "of a column c holding it, as a float); best[r, 1] = (-inf, 0), which never wins, so that "
        "a row's bests are a whole 16-byte pack for the ranks to exchange. The ranks' bests side "
        "by side, ranks in vocabulary order, give the row's target argmax over the whole "
        "vocabulary as vLLM's rejection sampler takes it: the token of the first largest logit."
    ),
    op_type="verify_greedy",
    axes={
        "n_rows": axis("Verify rows: each request's draft rows, then its bonus row.", 1, 4096, is_var=True),
        "n_cols": axis("Columns of this call: a rank's share of the vocabulary.", 16, 2**24),
    },
    inputs={
        "logits": TensorSpec(
            description="The target's logits of the verify rows on these columns, from its float32 head.",
            shape=("n_rows", "n_cols"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "first_token": ScalarSpec(
            description="The token id of the first column.",
            dtype=DType.INT32,
            interval=(0, 2**24),
            default=0,
        ),
    },
    outputs={
        "best": TensorSpec(
            description="Each row's largest logit and its lowest token as a float, then (-inf, 0).",
            shape=("n_rows", 2, 2),
            dtype=_FP32,
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=ErgoVerifyBestReference(),
    baseline=ErgoVerifyBestBaseline(),
)

CONTRACTS = (ERGO_VERIFY_BEST,)

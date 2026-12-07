# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds of Muse Spark's DSpark draft on a vocabulary split over the TP ranks.

The draft's backbone gives every request the base logits of all its draft positions at once; the
rounds then sample the positions left to right, each from its base logits plus a bias that the
Markov head computes from the token sampled before it (vLLM's
``DSparkSpeculator._sample_markov_chain`` with ``MuseSparkDSparkForCausalLM``'s output
transform). vLLM gathers the base logits of the whole vocabulary on every rank and every rank
then runs every round on all of it, reading the whole Markov projection each round. Here a
rank keeps its own columns: a round is one op call on them, which leaves their best candidate
for the ranks to exchange, and after the last round one more call writes the logits vLLM keeps
for verification from the ranks' biased logits side by side."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
)
from aklr.plugins.vllm.models.muse_spark.draft_markov.baseline import (
    MuseSparkDraftMarkovFinishBaseline,
    MuseSparkDraftMarkovRoundBaseline,
)
from aklr.plugins.vllm.models.muse_spark.draft_markov.reference import (
    MuseSparkDraftMarkovFinishReference,
    MuseSparkDraftMarkovRoundReference,
)

__all__ = ["CONTRACTS", "MUSE_SPARK_DRAFT_MARKOV_FINISH", "MUSE_SPARK_DRAFT_MARKOV_ROUND"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)

_N_REQS = axis("Requests drafted in this call.", 1, 1024, is_var=True)
# reached through slots: any size serves
_N_SLOTS = axis("Request slots: rows of temperature, seeds and cache.", 1, 65536, is_var=True, any_size=True)
_N_ROUNDS = axis("Draft tokens a request: the Markov rounds.", 1, 64)
_VOCAB = axis("Vocabulary size.", 16, 2**24)
_N_CAND = axis(
    "Candidates a request: every rank's bests of one round, side by side.", 2, 65536, multiple_of=2
)

_SLOTS = TensorSpec(
    description="Each request's distinct slot, or -1 for a padding request.",
    shape=("n_reqs",),
    dtype=_INT64,
    distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1", distinct=True),
)
_CANDIDATES_DESCRIPTION = (
    "the bests of a round, every rank's side by side: (score, token as a float) pairs. A request's token "
    "of that round is the token of its first largest score, cut to an integer in [0, vocab - 1]."
)
_MULTIPLIER = ScalarSpec(
    description="The output multiplier of the draft's logits.",
    dtype=DType.FLOAT32,
    interval=(2.0**-10, 1.0),
    default=0.17677669227123260498046875,
)
_SOFT_CAP = ScalarSpec(
    description="The soft cap of the draft's logits.",
    dtype=DType.FLOAT32,
    interval=(1.0, 1024.0),
    default=20.0,
)
_TRANSFORM = (
    "x = bf16(soft_cap * tanh(float32(biased) * multiplier * (1 / soft_cap))), every step in float32 "
    "and the result rounded to the logits' dtype"
)
_SAMPLED_FROM = (
    "The finish caches the x a round samples from, and vLLM's rejection sampler verifies each draft token "
    "against it: a round kernel and a finish kernel served together compute x by the same operations in the "
    "same order, bit for bit, which their bounds against the reference do not compare."
)

MUSE_SPARK_DRAFT_MARKOV_ROUND = OpContract(
    contract_id="muse_spark_draft_markov_round@1.0",
    description=(
        "One Markov round on the columns [first_token, first_token + n_cols) of the vocabulary. "
        "For each request r, with t = the token of candidates[r], or prev[r] without candidates "
        "(the first round): bias = bf16(proj_weight @ embed_weight[t]); biased[r, round_idx] = "
        "bf16(logits[r, round_idx] + bias); " + _TRANSFORM + "; a column's score is x / "
        "temperature[s] + noise(seeds[s], round_idx, positions[r, round_idx] - 1, token) for a "
        "request with a slot s = slots[r] >= 0 and a temperature other than 0, else x. "
        "best[r, 0] is the largest score of the columns and its lowest token as a float; "
        "best[r, 1] is (-inf, 0), which never wins: a request's bests are then a whole 16-byte "
        "pack for the ranks to exchange. With candidates, "
        "picked[r, round_idx - 1] = t. The noise is vLLM's draft Gumbel noise: murmur3 over the "
        "seed with round_idx in its high word, the position plus 2**30 and the token id, as a "
        "uniform u in (0, 1), then -log(-log1p(-u)). " + _SAMPLED_FROM
    ),
    op_type="draft_markov",
    axes={
        "n_reqs": _N_REQS,
        "n_slots": _N_SLOTS,
        "n_rounds": _N_ROUNDS,
        "n_cols": axis("Columns of this call: a rank's share of the vocabulary.", 16, 2**24),
        "vocab": _VOCAB,
        "rank": axis("Width of the Markov embedding.", 16, 4096, multiple_of=16),
        "n_cand": _N_CAND,
    },
    attrs={
        "has_candidates": attr(
            "Whether candidates are passed: every round but the first, which starts from prev and "
            "writes no token.",
            True,
            False,
            default=True,
            abbrev="candidates",
        ),
    },
    constraints=("n_reqs <= n_slots", "n_cols <= vocab"),
    inputs={
        "logits": TensorSpec(
            description="The draft's base logits of every request's draft positions, on these columns.",
            shape=("n_reqs", "n_rounds", "n_cols"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "embed_weight": TensorSpec(
            description="The Markov head's embedding of the previous token.",
            shape=("vocab", "rank"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "proj_weight": TensorSpec(
            description="The rows of these columns of the Markov head's projection to a bias.",
            shape=("n_cols", "rank"),
            dtype=_BF16,
            # a bias of about N(0, 1) on N(0, 1) embeddings
            distribution=LecunNormalDistribution(fan_in="rank"),
            lifetime="weight",
        ),
        "prev": TensorSpec(
            description="Each request's token before its first draft position; read without candidates.",
            shape=("n_reqs",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "slots": _SLOTS,
        "positions": TensorSpec(
            description="The position of each draft token; its noise is keyed by the position before it.",
            shape=("n_reqs", "n_rounds"),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=1, hi=2**30),
        ),
        "temperature": TensorSpec(
            description="Each slot's sampling temperature; 0 takes the largest logit.",
            shape=("n_slots",),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "seeds": TensorSpec(
            description="Each slot's sampling seed.",
            shape=("n_slots",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=-(2**62), hi=2**62),
        ),
        "biased": TensorSpec(
            description="Every round's biased logits on these columns; this round's row is written.",
            shape=("n_reqs", "n_rounds", "n_cols"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            mutable=True,
            # two float32 sums of one bias can round to neighbouring bf16 values, and so can the
            # bf16 sum with the base logit: a step of the larger operand each
            error_bounds=ToleranceBound(absolute_tolerance=2**-4, relative_tolerance=2**-6),
        ),
        "picked": TensorSpec(
            description=(
                "Each request's tokens of the rounds so far; with candidates, the round before's "
                "column is written."
            ),
            shape=("n_reqs", "n_rounds"),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "candidates": TensorSpec(
            description="Of the round before, " + _CANDIDATES_DESCRIPTION,
            shape=("n_reqs", "n_cand", 2),
            dtype=_FP32,
            present_when="has_candidates",
            distribution=FiniteDistribution(),
        ),
        "multiplier": _MULTIPLIER,
        "soft_cap": _SOFT_CAP,
        "round_idx": ScalarSpec(
            description="The round: a draft position. Not 0 with candidates.",
            dtype=DType.INT32,
            interval=(0, 63),
            default=1,
        ),
        "first_token": ScalarSpec(
            description="The token id of the first column.",
            dtype=DType.INT32,
            interval=(0, 2**24),
            default=25256,
        ),
    },
    outputs={
        "best": TensorSpec(
            description="The columns' largest score and its token as a float, then (-inf, 0).",
            shape=("n_reqs", 2, 2),
            dtype=_FP32,
            # as the round's own biased logits and noise decide: the reference's check
            error_bounds=_EXACT,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MuseSparkDraftMarkovRoundReference(),
    baseline=MuseSparkDraftMarkovRoundBaseline(),
)

MUSE_SPARK_DRAFT_MARKOV_FINISH = OpContract(
    contract_id="muse_spark_draft_markov_finish@1.0",
    description=(
        "After the last Markov round: out[r] is picked[r], the tokens of the rounds before, "
        "with the token of candidates[r] in its last column; and a request with a slot s = "
        "slots[r] >= 0 stores, for every round i, cache[s, i] = x of biased[r, i], the rounds' "
        "biased logits on the whole vocabulary: " + _TRANSFORM + ". " + _SAMPLED_FROM
    ),
    op_type="draft_markov",
    axes={
        "n_reqs": _N_REQS,
        "n_slots": _N_SLOTS,
        "n_rounds": _N_ROUNDS,
        "vocab": _VOCAB,
        "n_cand": _N_CAND,
    },
    constraints=("n_reqs <= n_slots",),
    inputs={
        "biased": TensorSpec(
            description="Every round's biased logits, the ranks' columns side by side.",
            shape=("n_reqs", "n_rounds", "vocab"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "slots": _SLOTS,
        "candidates": TensorSpec(
            description="Of the last round, " + _CANDIDATES_DESCRIPTION,
            shape=("n_reqs", "n_cand", 2),
            dtype=_FP32,
            distribution=FiniteDistribution(),
        ),
        "cache": TensorSpec(
            description=(
                "The draft logits kept for verification, before temperature: the rows of each "
                "request with a slot are written, every other row is left as it is."
            ),
            shape=("n_slots", "n_rounds", "vocab"),
            # the dtype of the model's head, as vLLM's DraftLogitsCache keeps them
            dtype=_BF16,
            distribution=FiniteDistribution(),
            mutable=True,
            error_bounds=tolerance(DType.BFLOAT16),
        ),
        "picked": TensorSpec(
            description="Each request's tokens of the rounds before the last; its last column is not read.",
            shape=("n_reqs", "n_rounds"),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "multiplier": _MULTIPLIER,
        "soft_cap": _SOFT_CAP,
    },
    outputs={
        "out": TensorSpec(
            description="Each request's draft tokens.",
            shape=("n_reqs", "n_rounds"),
            dtype=_INT64,
            error_bounds=_EXACT,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MuseSparkDraftMarkovFinishReference(),
    baseline=MuseSparkDraftMarkovFinishBaseline(),
)

CONTRACTS = (MUSE_SPARK_DRAFT_MARKOV_ROUND, MUSE_SPARK_DRAFT_MARKOV_FINISH)

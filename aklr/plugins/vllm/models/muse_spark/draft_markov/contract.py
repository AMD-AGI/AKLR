# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds of Muse Spark's DSpark draft as vLLM runs them
(``DSparkSpeculator._sample_markov_chain`` with ``MuseSparkDSparkForCausalLM``'s output transform).

The draft's backbone gives every request the base logits of all its draft positions at once; the
rounds then sample the positions left to right, each from its base logits plus a bias that the
Markov head computes from the token sampled before it. vLLM samples with Gumbel-max noise keyed
by the request's seed, the round, the position and the token, and keeps each round's logits for
the next step's verification."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LecunNormalDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    axis,
)
from aklr.plugins.vllm.models.muse_spark.draft_markov.baseline import MuseSparkDraftMarkovBaseline
from aklr.plugins.vllm.models.muse_spark.draft_markov.reference import MuseSparkDraftMarkovReference

__all__ = ["CONTRACTS", "MUSE_SPARK_DRAFT_MARKOV"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))

MUSE_SPARK_DRAFT_MARKOV = OpContract(
    contract_id="muse_spark_draft_markov@1.0",
    description=(
        "For each request r and round i in order, with t = prev[r] in round 0 and the token "
        "of round i - 1 after it: bias = bf16(proj_weight @ embed_weight[t]); x = soft_cap * "
        "tanh(float32(bf16(logits[r, i] + bias)) * multiplier * (1 / soft_cap)), every step in "
        "float32; a request with a slot s = slots[r] >= 0 stores x in cache[s, i]; out[r, i] is "
        "the lowest token of the largest x / temperature[s] + noise(seeds[s], i, "
        "positions[r, i] - 1, token), or of the largest x at temperature 0 and for a request "
        "without a slot. The noise is vLLM's draft Gumbel noise: murmur3 over the seed with i "
        "in its high word, the position plus 2**30 and the token id, as a uniform u in (0, 1), "
        "then -log(-log1p(-u))."
    ),
    op_type="draft_markov",
    axes={
        "n_reqs": axis("Requests drafted in this call.", 1, 1024, is_var=True),
        # reached through slots: any size serves
        "n_slots": axis(
            "Request slots: rows of temperature, seeds and cache.", 1, 65536, is_var=True, any_size=True
        ),
        "n_rounds": axis("Draft tokens a request: the Markov rounds.", 1, 64),
        "vocab": axis("Vocabulary size.", 16, 2**24),
        "rank": axis("Width of the Markov embedding.", 16, 4096, multiple_of=16),
    },
    constraints=("n_reqs <= n_slots",),
    inputs={
        "logits": TensorSpec(
            description="The draft's base logits of every request's draft positions.",
            shape=("n_reqs", "n_rounds", "vocab"),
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
            description="The Markov head's projection of that embedding to a bias over the vocabulary.",
            shape=("vocab", "rank"),
            dtype=_BF16,
            # a bias of about N(0, 1) on N(0, 1) embeddings
            distribution=LecunNormalDistribution(fan_in="rank"),
            lifetime="weight",
        ),
        "prev": TensorSpec(
            description="Each request's token before its first draft position.",
            shape=("n_reqs",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "slots": TensorSpec(
            description="Each request's distinct slot, or -1 for a padding request.",
            shape=("n_reqs",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1", distinct=True),
        ),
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
        "cache": TensorSpec(
            description=(
                "The draft logits kept for verification, before temperature: row [s, i] is "
                "written for each request with slot s, every other row is left as it is."
            ),
            shape=("n_slots", "n_rounds", "vocab"),
            dtype=_FP32,
            distribution=FiniteDistribution(),
            mutable=True,
            # two float32 sums of one bias can round to neighbouring bf16 values, and so can the
            # bf16 sum with the base logit: a step of the larger operand, which the transform
            # scales by multiplier <= 1
            error_bounds=ToleranceBound(absolute_tolerance=2**-4, relative_tolerance=2**-6),
        ),
        "multiplier": ScalarSpec(
            description="The output multiplier of the draft's logits.",
            dtype=DType.FLOAT32,
            interval=(2.0**-10, 1.0),
            default=0.17677669227123260498046875,
        ),
        "soft_cap": ScalarSpec(
            description="The soft cap of the draft's logits.",
            dtype=DType.FLOAT32,
            interval=(1.0, 1024.0),
            default=20.0,
        ),
    },
    outputs={
        "out": TensorSpec(
            description="Each request's draft tokens.",
            shape=("n_reqs", "n_rounds"),
            dtype=_INT64,
            # as its cache row and noise decide: the reference's check
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MuseSparkDraftMarkovReference(),
    baseline=MuseSparkDraftMarkovBaseline(),
)

CONTRACTS = (MUSE_SPARK_DRAFT_MARKOV,)

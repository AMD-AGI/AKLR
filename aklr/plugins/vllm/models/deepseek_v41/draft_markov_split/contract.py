# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash's DSpark draft Markov chain on a vocabulary split over the TP ranks.

The draft's backbone gives every request the base logits of all its draft steps at once; the steps then sample the
draft tokens left to right, each from its base logits plus the bias the Markov head computes from the token before
it (vLLM's ``DSparkSpeculator._sample_sequential``, which vLLM 0.35.0 runs on ROCm with ``--monokernel`` as the
fused launches of ``models/deepseek_v41/amd/ops/fused_markov.py``). vLLM gathers the base logits of the whole
vocabulary on every rank, and every rank then runs every step on all of it, reading the whole Markov projection each
step. Here every rank of the group calls the op once with its own columns of the base logits, and the ranks' calls
together give every rank the draft tokens.

It has ``ranks="tp_size"``: a rank's call carries its own columns (``logits``), the rest is the same on every rank."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LeadingFiniteDistribution,
    LecunNormalDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import (
    DTypeSpec,
    LayoutVariant,
    LayoutVariantsSpec,
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.deepseek_v41.draft_markov_split.baseline import DraftMarkovSplitBaseline
from aklr.plugins.vllm.models.deepseek_v41.draft_markov_split.reference import DraftMarkovSplitReference

__all__ = ["CONTRACTS", "DEEPSEEK_V41_DRAFT_MARKOV_SPLIT"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)


def _shared(description, shape, dtype, distribution, **kwargs):
    return TensorSpec(
        description=description, shape=shape, dtype=dtype, distribution=distribution, shared=True, **kwargs
    )


DEEPSEEK_V41_DRAFT_MARKOV_SPLIT = OpContract(
    contract_id="deepseek_v41_draft_markov_split@1.0",
    description=(
        "Every rank of the TP group calls the op once, logits its columns [rank * n_cols, (rank + 1) * n_cols) of the "
        "draft's base logits; the other inputs are the same on every rank. For each request r, step s = 0 .. "
        "n_steps - 1, with t = input_ids[anchor_idx[r]] at step 0 and tokens[r, s - 1] after: bias = "
        "bf16(float32(proj_weight) @ float32(embed_weight[t])); a column v's logit x = bf16(float32(base[r, s, v]) + "
        "float32(bias[v])), base the ranks' logits side by side; with the slot q = slots[r, s] >= 0 and "
        "temperature[q] != 0, its score is x / temperature[q] + noise(seeds[q], s, positions[r, s] - 1, v), else x; "
        "tokens[r, s] is the column of the largest score, the lowest of equal ones (-0 equal to +0), the same on "
        "every rank. A step with a slot q stores x into cache[q, s]: every column where the temperature is not 0 (a "
        "request vLLM samples, whose verification reads the row), at least this rank's columns where it is 0 (vLLM "
        "never reads a greedy request's draft logits; its other columns are unspecified). Two requests with one slot "
        "at a step leave that cache row unspecified; every other cache row is left as it is. The noise is vLLM's "
        "float32 draft Gumbel noise: murmur3 over the seed with s in its high word, the position plus 2**30 and the "
        "token id, as a uniform u in (0, 1), then -log(-log1p(-u)). Up to 5 requests vLLM's fused launches compute "
        "each bias as a float32 sum in their own order, and the tokens and logits are theirs, bit for bit, where the "
        "op is served; for more, vLLM's loop takes each bias from a GEMM whose float32 sums have no fixed order, and "
        "the op's tokens and logits are the step's within the bias's and the logit's bf16 roundings, a token whose "
        "score is within them of the largest passing (the reference's check)."
    ),
    op_type="draft_markov_split",
    axes={
        "n_reqs": axis("Requests drafted in this call.", 1, 1024, is_var=True),
        "n_steps": axis("Draft tokens a request: the Markov steps.", 1, 64),
        "n_cols": axis("Columns of a rank: its share of the vocabulary.", 16, 2**24),
        "vocab": axis("Vocabulary size.", 16, 2**24),
        "rank": axis("Width of the Markov embedding.", 16, 4096, multiple_of=16),
        # reached through slots and anchor_idx: any size serves
        "n_slots": axis(
            "Request slots: rows of temperature, seeds and cache.", 1, 65536, is_var=True, any_size=True
        ),
        "n_tokens": axis("Entries of the step's input ids.", 1, 2**20, is_var=True, any_size=True),
    },
    attrs={
        "tp_size": attr("Ranks of the TP group.", 4, 2, 8, default=4, param_name="tp_size", abbrev="tp"),
    },
    constraints=("vocab == n_cols * tp_size",),
    inputs={
        "logits": TensorSpec(
            description="The draft's base logits of every request's draft steps, on this rank's columns.",
            shape=("n_reqs", "n_steps", "n_cols"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "embed_weight": _shared(
            "The Markov head's embedding of the previous token (markov_w1).",
            ("vocab", "rank"),
            _BF16,
            FiniteDistribution(),
            lifetime="weight",
        ),
        "proj_weight": _shared(
            "The Markov head's projection to a bias (markov_w2), every row: a rank's call reads its columns' rows.",
            ("vocab", "rank"),
            _BF16,
            # a bias of about N(0, 1) on N(0, 1) embeddings
            LecunNormalDistribution(fan_in="rank"),
            lifetime="weight",
        ),
        "input_ids": _shared(
            "The step's input ids: a request's token before its first draft step is at its anchor.",
            ("n_tokens",),
            DTypeSpec(any_of=(DType.INT32,)),
            IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "anchor_idx": _shared(
            "Each request's anchor: the index of its token before the draft steps in input_ids.",
            ("n_reqs",),
            _INT64,
            IntRangeDistribution(lo=0, hi="n_tokens - 1"),
        ),
        "slots": _shared(
            "Each request's slot at each step (vLLM's sample_idx_mapping), -1 for none (a padding request).",
            ("n_reqs", "n_steps"),
            _INT64,
            IntRangeDistribution(lo=-1, hi="n_slots - 1"),
        ),
        "positions": _shared(
            "The position of each draft token; its noise is keyed by the position before it.",
            ("n_reqs", "n_steps"),
            _INT64,
            IntRangeDistribution(lo=1, hi=2**30),
        ),
        "temperature": _shared(
            "Each slot's sampling temperature; 0 takes the largest logit.",
            ("n_slots",),
            DTypeSpec(any_of=(DType.FLOAT32,)),
            # half the slots sampled, half greedy
            LeadingFiniteDistribution(filled="n_slots // 2", dim=0),
        ),
        "seeds": _shared(
            "Each slot's sampling seed.",
            ("n_slots",),
            _INT64,
            IntRangeDistribution(lo=-(2**62), hi=2**62),
        ),
        "cache": _shared(
            "The draft logits kept for verification, before temperature (vLLM's replicated draft logits cache).",
            ("n_slots", "n_steps", "vocab"),
            _BF16,
            FiniteDistribution(),
            mutable=True,
            # the rows written by the logits of the call's own tokens (the reference's check)
            error_bounds=_EXACT,
        ),
    },
    outputs={
        "tokens": TensorSpec(
            description="Each request's draft tokens, the same on every rank.",
            shape=("n_reqs", "n_steps"),
            dtype=_INT64,
            # as the call's own logits decide (the reference's check)
            error_bounds=_EXACT,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    ranks="tp_size",
    reference=DraftMarkovSplitReference(),
    baseline=DraftMarkovSplitBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_DRAFT_MARKOV_SPLIT,)

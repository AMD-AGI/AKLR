# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3.1's DSpark draft samples its k draft tokens one after another (``DSparkSpeculator._sample_sequential``): each
step's logits are the draft's base logits plus a Markov bias of the previous token (``markov_w1`` row times
``markov_w2``, 163840 x 512 bf16), drawn by vLLM's Gumbel sampler and cached for the rejection sampler. vLLM's
Kimi-K3.1 image runs the k steps as amd_kernels' one launch (``akr_sampling.markov_sequential``), on every TP rank over
the whole vocabulary: every rank reads all 168 MB of ``markov_w2`` every step. This op splits the vocabulary over the
TP group: each rank's call computes its slice of every step and the ranks exchange the step's maximum, so that every
rank draws the same tokens and caches the logits of its own rows."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
    TensorSpec,
    attr,
    axis,
)
from aklr.plugins.vllm.models.kimi_k3.markov_gumbel_tp.baseline import KimiK3MarkovGumbelTpBaseline
from aklr.plugins.vllm.models.kimi_k3.markov_gumbel_tp.reference import KimiK3MarkovGumbelTpReference

__all__ = ["CONTRACTS", "KIMI_K3_MARKOV_GUMBEL_TP"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_INT64 = DTypeSpec(any_of=(DType.INT64,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)

KIMI_K3_MARKOV_GUMBEL_TP = OpContract(
    contract_id="kimi_k3_markov_gumbel_tp@1.0",
    description=(
        "Every rank q of the TP group calls the op once; the vocabulary is cut into tp_size equal slices, slice q "
        "rank q's, and a token's logit and noise read its owner's call (in vLLM every rank's operands are the same). "
        "Per step s and row r, with prev the owner's input_ids[anchor_idx[r]] at step 0 and the row's step s - 1 token "
        "after it: bias[v] = bf16(sum_j f32(w1[prev, j]) * f32(w2[v, j])), logits[v] = bf16(f32(base[r, s, v]) + "
        "f32(bias[v])); with slot = idx_mapping[r, s] and T = temperature[slot] (0 for slot < 0), the noised value is "
        "the logit at T = 0, else logits[v] / T plus vLLM's drafting Gumbel noise of token v (murmur3 uniform of "
        "seeds[slot] ^ (s << 32), sample_pos[r, s] - 1 + 2**30 and v; -log(-log1p_neg_stable(u)) in float32). "
        "tokens[r, s] is the first token of the largest noised value, the same on every rank. Each rank writes, for "
        "each row and step whose slot >= 0 has row_mapping[slot] >= 0 in its own call, the row's logits of every "
        "token into cache[row_mapping[slot], s]; a cache row two rows take at one step is unspecified, every other "
        "element is left as it was. The bias may be one bf16 unit off (its sum order is free) and a token on a near "
        "tie may differ (vLLM's own loop, amd_kernels' launch)."
    ),
    op_type="markov_gumbel_tp",
    axes={
        "n_rows": axis("Requests of the draft step, the same on every rank.", 1, 64, is_var=True),
        "n_steps": axis("Draft tokens a request (k), the same on every rank.", 1, 8),
        "vocab": axis("Tokens of the vocabulary.", 256, 262144, multiple_of=128),
        "rank_dim": axis("The Markov head's rank.", 32, 1024, multiple_of=32),
        "n_tokens": axis("Entries of the step's input ids.", 1, 1 << 20, is_var=True, any_size=True),
        "n_slots": axis("Request slots of the speculator.", 1, 4096, is_var=True, any_size=True),
        "n_cache_rows": axis("Rows of this rank's draft logits cache.", 1, 4096, is_var=True, any_size=True),
    },
    constraints=(
        "vocab % (tp_size * 128) == 0",
        # the launch takes the cache's bytes as a 32-bit argument
        "n_cache_rows * n_steps * vocab * 2 < 2147483648",
    ),
    attrs={
        "tp_size": attr("Ranks of the TP group.", 8, 1, default=8, param_name="tp_size", abbrev="tp"),
    },
    inputs={
        "base": TensorSpec(
            description="The draft's base logits of each row's draft steps.",
            shape=("n_rows", "n_steps", "vocab"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "w1": TensorSpec(
            description="markov_w1: the Markov embedding of each previous token.",
            shape=("vocab", "rank_dim"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="markov_w2: each token's bias projection.",
            shape=("vocab", "rank_dim"),
            dtype=_BF16,
            # biases about N(0, 1) from N(0, 1) embeddings
            distribution=LecunNormalDistribution(fan_in="rank_dim"),
            lifetime="weight",
        ),
        "input_ids": TensorSpec(
            description="The step's input ids, the anchor (bonus) tokens among them.",
            shape=("n_tokens",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "anchor_idx": TensorSpec(
            description="Each row's anchor token's index in input_ids: step 0's previous token.",
            shape=("n_rows",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi="n_tokens - 1"),
        ),
        "idx_mapping": TensorSpec(
            description="Each row's request slot at each step, < 0 for a row with no request.",
            shape=("n_rows", "n_steps"),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=-1, hi="n_slots - 1"),
        ),
        "sample_pos": TensorSpec(
            description="The position of each row's token of each step (its draw is keyed at the one before).",
            shape=("n_rows", "n_steps"),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=1, hi=1 << 24),
        ),
        "temperature": TensorSpec(
            description="Each slot's sampling temperature (0: greedy).",
            shape=("n_slots",),
            dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
            distribution=LogUniformDistribution(log2_lo=-2.0, log2_hi=1.0),
        ),
        "seeds": TensorSpec(
            description="Each slot's sampling seed.",
            shape=("n_slots",),
            dtype=_INT64,
            distribution=IntRangeDistribution(lo=0, hi=1 << 62),
        ),
        "row_mapping": TensorSpec(
            description=(
                "Each slot's row in this rank's cache, -1 where another rank caches it (vLLM's batch-sharded "
                "DraftLogitsCache.row_mapping; a replicated cache's is the identity)."
            ),
            shape=("n_slots",),
            dtype=DTypeSpec(any_of=(DType.INT32,)),
            # not distinct: a batch-sharded cache maps every slot another rank caches to -1, and the reference leaves a
            # row several slots take unspecified
            distribution=IntRangeDistribution(lo=-1, hi="n_cache_rows - 1"),
        ),
        "cache": TensorSpec(
            description="This rank's draft logits cache: a request's logits before temperature, a column a step.",
            shape=("n_cache_rows", "n_steps", "vocab"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
            mutable=True,
            # a written logit within a bf16 unit of itself and of its bias (the reference's check)
            error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=2**-6),
        ),
    },
    outputs={
        "tokens": TensorSpec(
            description="Each row's draft token of each step.",
            shape=("n_rows", "n_steps"),
            dtype=_INT64,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=KimiK3MarkovGumbelTpReference(),
    baseline=KimiK3MarkovGumbelTpBaseline(),
)

CONTRACTS = (KIMI_K3_MARKOV_GUMBEL_TP,)

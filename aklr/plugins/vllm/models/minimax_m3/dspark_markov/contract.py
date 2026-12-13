# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""One position of the DSpark draft's sequential Markov sampling (vLLM 0.35's
``DSparkSpeculator._sample_markov_chain``, ``v1/worker/gpu/spec_decode/dspark/speculator.py``), as MiniMax-M3.1's
draft runs it: the probabilistic draft with the Markov bias fused into the Gumbel kernel (``_fuse_markov_bias``), no
confidence head, a replicated draft logits cache.

At each position vLLM runs the Markov embedding of the previous token (an embedding row), the bias GEMM over the
draft vocabulary (``markov_w2``), then ``_sample_logits``: ``sample_pos - 1``, a contiguous copy of the position's
request-state column, ``_gumbel_sample_kernel`` (the bias add, the cache's store, a block's Gumbel-max),
``_gumbel_combine_kernel`` (the blocks' winner), and the copy into ``out_tokens``. The op takes everything of that but
the GEMM: the bias is its input, vLLM's own GEMM's output (AKLR's gemm@1.0 serves it), so the cache it writes is
bitwise vLLM's. It ends with the next position's Markov embedding row (``markov_w1[token]``), the GEMM's next input.

The random draw is vLLM's own, a counter hash with no generator state: murmur3 of the request's seed mixed with the
position's cache column (``spec_step_seed``), the position before the sampled token salted for drafting, and the
token id, made a uniform and then Gumbel noise as ``gumbel.py`` does. The same inputs draw the same noise, so a
kernel is held to vLLM's tokens, not to a distribution test: equal, except on a near-tie of two tokens' noised
scores, within what a log's or a division's last bit moves (the reference's ``check``)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
    LogUniformDistribution,
    ToleranceBound,
)
from aklr.core.contract.spec import DTypeSpec, LayoutVariant, LayoutVariantsSpec, ScalarSpec, TensorSpec, axis
from aklr.plugins.vllm.models.minimax_m3.dspark_markov.baseline import MinimaxM3DsparkMarkovStepBaseline
from aklr.plugins.vllm.models.minimax_m3.dspark_markov.reference import MinimaxM3DsparkMarkovStepReference

__all__ = ["CONTRACTS", "MINIMAX_M3_DSPARK_MARKOV_STEP"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)

# Two rows that name one request state at a position write one draft_logits slot. That slot is not defined and is
# not compared (the reference's check skips it, and compares every other slot exactly):
# - serving never has it: vLLM's prepare kernel gives each request row its own state, a padding row -1;
# - the contract's draws do: no AKLR distribution draws a column of integers distinct across rows (IntRange's
#   distinct holds along the last dim), so idx_map's draws put 8-9 pairs of rows on one slot at 48 rows of 96 states;
# - vLLM's own kernel races there too: its programs overwrite the slot block by block and keep any row's values, so
#   no row's logits are the slot's to compare against;
# - so the contract leaves the slot's value unspecified (its description) and the check does not compare it. Defining
#   it (the last row's, say) would cost every served call a search for a case serving never has.
MINIMAX_M3_DSPARK_MARKOV_STEP = OpContract(
    contract_id="minimax_m3_dspark_markov_step@1.0",
    description=(
        "Position `step` of the DSpark draft's Markov chain for every request row r: logits = bf16(base_logits[r, "
        "step] + bias[r]); where idx_map[r, step] = q >= 0, draft_logits[q, step] = logits; then out_tokens[r, step] "
        "= argmax over the vocabulary of logits / t + g (t = temperature[q], g vLLM's Gumbel noise of seed "
        "seeds[q] ^ (step << 32), position sample_pos[r, step] - 1 + 2**30 and the token id), or of logits where t "
        "is 0 or q is -1; embed[r] = markov_w1[out_tokens[r, step]]. A "
        "draft_logits slot two rows write is unspecified (vLLM's own kernel races there too; served calls write "
        "distinct request states). step < n_spec."
    ),
    op_type="dspark_markov",
    axes={
        "n_reqs": axis("Draft request rows of the step.", 1, 1024, is_var=True),
        "n_spec": axis("Draft positions a request (num_speculative_tokens).", 1, 16),
        "vocab": axis("Draft vocabulary.", 64, 262144, multiple_of=8),
        "rank": axis("Markov embedding rank.", 8, 1024, multiple_of=8),
        "cache_rows": axis("Request states: the draft logits cache's rows (max_num_reqs).", 1, 4096),
    },
    inputs={
        "base_logits": TensorSpec(
            description="The backbone's draft logits, every position of every row (compute_draft_logits).",
            shape=("n_reqs", "n_spec", "vocab"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "bias": TensorSpec(
            description="This position's Markov bias: vLLM's markov_bias GEMM on the previous token's embedding.",
            shape=("n_reqs", "vocab"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "idx_map": TensorSpec(
            description="Each row's request state at each position (sample_idx_mapping); -1 an inert row.",
            shape=("n_reqs", "n_spec"),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=-1, hi="cache_rows - 1"),
        ),
        "sample_pos": TensorSpec(
            description="Each row's predicted token position at each position (sample_pos).",
            shape=("n_reqs", "n_spec"),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi=1 << 20),
        ),
        "temperature": TensorSpec(
            description="Each request state's sampling temperature.",
            shape=("cache_rows",),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=-2, log2_hi=1),
        ),
        "seeds": TensorSpec(
            description="Each request state's sampling seed.",
            shape=("cache_rows",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=-(1 << 62), hi=1 << 62),
        ),
        "markov_w1": TensorSpec(
            description="The Markov head's token embedding (markov_w1.weight).",
            shape=("vocab", "rank"),
            dtype=_BF16,
            distribution=_FINITE,
            lifetime="weight",
        ),
        "draft_logits": TensorSpec(
            description=(
                "The draft logits cache (DraftLogitsCache.values), replicated: the biased logits the draft sampled "
                "from, read by the rejection sampler; the op writes row idx_map[r, step], column step, of each row "
                "with a request state."
            ),
            shape=("cache_rows", "n_spec", "vocab"),
            dtype=_BF16,
            distribution=_FINITE,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "out_tokens": TensorSpec(
            description="The draft tokens (draft_tokens[:n_reqs]); the op writes column step.",
            shape=("n_reqs", "n_spec"),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "step": ScalarSpec(
            description="The draft position, below n_spec.",
            dtype=DType.INT32,
            interval=(0.0, 15.0),
            default=0,
        ),
    },
    outputs={
        "embed": TensorSpec(
            description="The sampled token's Markov embedding row: the next position's bias GEMM input.",
            shape=("n_reqs", "rank"),
            dtype=_BF16,
            error_bounds=_EXACT,
        )
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    reference=MinimaxM3DsparkMarkovStepReference(),
    baseline=MinimaxM3DsparkMarkovStepBaseline(),
)

CONTRACTS = (MINIMAX_M3_DSPARK_MARKOV_STEP,)

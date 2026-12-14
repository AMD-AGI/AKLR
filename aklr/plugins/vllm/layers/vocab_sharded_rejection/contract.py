# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""vLLM 0.35's speculative verification (``rejection_sample``, ``v1/worker/gpu/spec_decode/rejection_sampler_utils.py``)
on the target's logits as the tensor-parallel lm_head leaves them, a vocabulary shard on each rank, rather than after
the logits' all-gather (``LogitsProcessor._gather_logits``: at 48 requests of 8 rows, MiniMax-M3.1's 200064 columns,
about 0.75 ms a step on MI355X).

vLLM's verification works on vocabulary blocks: a block's statistics (8192 columns: the target's max and summed
exponentials, or its max and argmax where the temperature is 0, and the draft's), each request's acceptance from the
blocks' statistics and the target's logit at each draft token, then the resampled token from blocks of 1024 columns
(a block's Gumbel-max of the residual distribution) reduced across the blocks. Every block reads only its own
columns, so the op gives each 8192 block to the rank its first column is on, moves the few columns of a block that
crosses into the next rank's shard to it, has each rank run vLLM's own block kernels on its blocks, and exchanges the
blocks' results: every rank then holds what vLLM's would, element for element, and runs vLLM's per-request kernels on
them. Its tokens are vLLM's, bit for bit, the random draws included (``tl.rand`` of the request's seed and position
for an acceptance, vLLM's murmur3 of seed, position and token id for a resampled token)."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
    derived_axis,
)
from aklr.plugins.vllm.layers.vocab_sharded_rejection.baseline import VocabShardedRejectionSampleBaseline
from aklr.plugins.vllm.layers.vocab_sharded_rejection.reference import VocabShardedRejectionSampleReference

__all__ = ["CONTRACTS", "VOCAB_SHARDED_REJECTION_SAMPLE"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_F32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
# the batch's index tensors as vLLM holds them: input ids int32 (draft_sampled), request states int64
_IDX = DTypeSpec(any_of=(DType.INT32, DType.INT64))
_FINITE = FiniteDistribution()
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)

VOCAB_SHARDED_REJECTION_SAMPLE = OpContract(
    contract_id="vocab_sharded_rejection_sample@1.0",
    description=(
        "Every rank r of the tensor-parallel group calls the op once, with logits_local the columns r * shard .. "
        "(r + 1) * shard - 1 of the target's logits T = the ranks' logits_local side by side (rank order), and the "
        "same other inputs. Request i has the rows [i, 0 .. n_spec] (flattened: i * (n_spec + 1) + j), its request "
        "state q = idx_mapping[i], its draft tokens draft_sampled[i, 1 .. n_spec]. sampled, num_sampled = vLLM "
        "0.35's rejection_sample(T, draft_logits (replicated, no row mapping), draft_sampled, cu_num_logits = "
        "i * (n_spec + 1), pos, idx_mapping, expanded_idx_mapping (q of each row), expanded_local_pos (the row's "
        "index in its request), temperature, seeds, n_spec, synthetic_rates where synthetic is 1, else None), "
        "with no block verification, no FLy window, no watermark, fp32 Gumbel noise and no masked vocabulary; the "
        "same on every rank. sampled's columns past num_sampled[i] - 1 are unspecified (vLLM's are never written)."
    ),
    op_type="vocab_sharded_rejection",
    axes={
        "n_reqs": axis("Requests of the verification step.", 1, 1024, is_var=True, any_size=True),
        "n_spec": axis("Draft tokens a request (num_speculative_tokens).", 1, 16),
        "vocab": axis("The target's vocabulary (columns of T), every rank's shard together.", 1024, 1 << 20),
        "shard": derived_axis("Columns of a rank's logits_local.", "vocab // tp_size"),
        "n_cols": derived_axis(
            "Rows a request: its last accepted token's and its n_spec draft tokens'.", "n_spec + 1"
        ),
        "cache_rows": axis("Request states: the draft logits cache's rows (max_num_reqs).", 1, 4096),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group.", 4, 2, 8, default=4, param_name="tp_size", abbrev="tp"
        ),
        "synthetic": attr(
            "1: vLLM's synthetic acceptance (a draft token accepted where the step's uniform is below "
            "synthetic_rates[step]); 0: the probability-ratio test.",
            1,
            0,
            default=1,
            param_name="synthetic",
            abbrev="syn",
        ),
    },
    inputs={
        "logits_local": TensorSpec(
            description="This rank's shard of the target's logits (the lm_head's columns, before any all-gather).",
            shape=("n_reqs", "n_cols", "shard"),
            dtype=_BF16,
            distribution=_FINITE,
        ),
        "draft_logits": TensorSpec(
            description="The draft logits cache (DraftLogitsCache.values), replicated: the draft's logits before "
            "temperature, by request state and draft step.",
            shape=("cache_rows", "n_spec", "vocab"),
            dtype=_BF16,
            distribution=_FINITE,
            shared=True,
        ),
        "draft_sampled": TensorSpec(
            description="Each row's input token (gather_draft_sampled): a request's rows 1 .. n_spec hold its draft "
            "tokens.",
            shape=("n_reqs", "n_cols"),
            dtype=_IDX,
            distribution=IntRangeDistribution(lo=0, hi="vocab - 1"),
            shared=True,
        ),
        "pos": TensorSpec(
            description="Each row's position (gather_draft_sampled).",
            shape=("n_reqs", "n_cols"),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi=1 << 20),
            shared=True,
        ),
        "idx_mapping": TensorSpec(
            description="Each request's request state.",
            shape=("n_reqs",),
            dtype=_IDX,
            distribution=IntRangeDistribution(lo=0, hi="cache_rows - 1"),
            shared=True,
        ),
        "temperature": TensorSpec(
            description="Each request state's sampling temperature.",
            shape=("cache_rows",),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=-2, log2_hi=1),
            shared=True,
        ),
        "seeds": TensorSpec(
            description="Each request state's sampling seed.",
            shape=("cache_rows",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=-(1 << 62), hi=1 << 62),
            shared=True,
        ),
        "synthetic_rates": TensorSpec(
            description="vLLM's conditional synthetic acceptance rate of each draft step (read where synthetic is 1).",
            shape=("n_spec",),
            dtype=_F32,
            distribution=LogUniformDistribution(log2_lo=-3, log2_hi=0),
            shared=True,
        ),
    },
    outputs={
        "sampled": TensorSpec(
            description="Each request's accepted draft tokens, then its resampled or bonus token; columns past "
            "num_sampled - 1 unspecified. The same on every rank.",
            shape=("n_reqs", "n_cols"),
            dtype=_I64,
            error_bounds=_EXACT,
        ),
        "num_sampled": TensorSpec(
            description="Each request's tokens in sampled: its accepted draft tokens plus one.",
            shape=("n_reqs",),
            dtype=_I32,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=VocabShardedRejectionSampleReference(),
    baseline=VocabShardedRejectionSampleBaseline(),
)

CONTRACTS = (VOCAB_SHARDED_REJECTION_SAMPLE,)

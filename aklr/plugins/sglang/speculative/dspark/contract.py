# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify step on SGLang 1.0.0's static verify graph (the routes are ``api.py``'s, a section each):

- the row argmax of verify logits whose vocabulary is split over the TP ranks (the verify logits), in
  ``torch.argmax``'s order (a NaN first, then the greater value, then the lower index): in one launch a rank whose
  ranks swap their bests themselves (``dspark_shard_argmax``);
- the tail of the static greedy epilogue after that argmax (the verify tail, SGLang's
  ``DsparkVerifyEpilogue.run_static``): the fused accept tail, the block accept lengths' copy, the engram history
  commit and the future relay's scatters, each output as SGLang's kernels write it."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DrawnIntRangeDistribution,
    DType,
    FiniteDistribution,
    IntRangeDistribution,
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
from aklr.plugins.sglang.speculative.dspark.baseline import (
    ShardArgmaxBaseline,
    VerifyTailBaseline,
)
from aklr.plugins.sglang.speculative.dspark.reference import (
    ShardArgmaxReference,
    VerifyTailReference,
)

__all__ = [
    "CONTRACTS",
    "DSPARK_SHARD_ARGMAX",
    "DSPARK_VERIFY_TAIL",
]

_I32 = DTypeSpec(any_of=(DType.INT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
_ROW_MAJOR = LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})
_INT32_MAX = 2**31 - 1

# --- the row argmax of the TP ranks' shards -----------------------------------------------------------------

DSPARK_SHARD_ARGMAX = OpContract(
    contract_id="dspark_shard_argmax@1.0",
    description=(
        "Every rank k of the tensor-parallel group calls the op once, with its own shard, start and pad. Per row r: "
        "of every rank's columns c below n_cols - pad (rank k's pad), the best (shard[r, c] as float32, start + c) "
        "(rank k's shard and start) in torch.argmax's order (a NaN first, then the greater value, then the lower "
        "index); index[r] is its index, the same on every rank, and 2**31 - 1 where no rank has such a column."
    ),
    op_type="dspark",
    axes={
        "n_rows": axis("Verify rows: requests times the tokens each verifies.", 1, 65536, is_var=True),
        "n_cols": axis("The rank's columns of the vocabulary.", 1, 1 << 24),
    },
    attrs={
        "tp_size": attr(
            "Ranks of the tensor-parallel group the vocabulary is split over.",
            4,
            default=4,
            param_name="tp_size",
            abbrev="tp",
        ),
    },
    inputs={
        "shard": TensorSpec(
            description="The rank's shard of the verify logits, in the head's dtype.",
            shape=("n_rows", "n_cols"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "start": ScalarSpec(
            description="The vocabulary index of the shard's first column.",
            dtype=DType.INT32,
            interval=(0, 1 << 30),
            default=0,
        ),
        "pad": ScalarSpec(
            description=(
                "The shard's last columns, at most n_cols, past the vocabulary: the last rank's of a padded one."
            ),
            dtype=DType.INT32,
            interval=(0, 1 << 24),
            default=0,
        ),
    },
    outputs={
        "index": TensorSpec(
            description="The row's argmax over the vocabulary, the same on every rank.",
            shape=("n_rows",),
            dtype=_I64,
            error_bounds=_EXACT,
        ),
    },
    layout_variants=_ROW_MAJOR,
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=ShardArgmaxReference(),
    baseline=ShardArgmaxBaseline(),
)

# --- the static greedy epilogue's tail ----------------------------------------------------------------------

# token ids: draws of 0 and 1, so that a draft matches its target half the time and the accept lengths vary
_TOKENS = DrawnIntRangeDistribution(lo=0, hi=_INT32_MAX, draw_lo=0, draw_hi=1)


def _per_request(description: str, dtype: DTypeSpec) -> TensorSpec:
    return TensorSpec(description=description, shape=("n_reqs",), dtype=dtype, error_bounds=_EXACT)


DSPARK_VERIFY_TAIL = OpContract(
    contract_id="dspark_verify_tail@1.0",
    description=(
        "Per request r of the drafts d = candidates[r, 1:] and the target's argmax t = target_predict[r]: correct_len "
        "= simulated_correct_len[0] where given, else the leading j with d[j] == t[j]; bonus = t[correct_len]; "
        "commit_lens = block_accept_lens = correct_len + 1; cap_trim_lens = 0; new_seq_lens = seq_lens + commit_lens; "
        "out_tokens = d[:correct_len], bonus, then zeros; gated_commit_lens = min(commit_lens, verify_lens) * gate[0]. "
        "Where verify_lens[r] and gate[0] are nonzero, the history row of slot s = req_pool_indices[r] becomes the "
        "last history_width of (history[s], candidates[r, :commit_lens]); at every s, relay_seq_lens[s] = "
        "new_seq_lens and relay_tokens[s] = bonus. Rows that share a slot (SGLang's padded rows, at slot 0) leave "
        "it one of theirs."
    ),
    op_type="dspark",
    axes={
        "n_reqs": axis("Requests in the verify step.", 1, 4096, is_var=True),
        "width": axis("Tokens a request verifies: its anchor and drafts.", 2, 64),
        "history_width": axis("Tokens of an engram history row: the largest n-gram less one.", 1, 64),
        "n_history_rows": axis("Rows of the engram history.", 1, 1 << 24, is_var=True, any_size=True),
        "n_slots": axis("Request slots of the future relay.", 1, 1 << 24, is_var=True, any_size=True),
    },
    attrs={
        "has_simulated_correct_len": attr(
            "Whether simulated_correct_len is passed.", False, True, default=False
        ),
    },
    constraints=("n_reqs <= n_slots", "n_slots <= n_history_rows"),
    inputs={
        "candidates": TensorSpec(
            description="Each request's verified tokens: its anchor, then its drafts.",
            shape=("n_reqs", "width"),
            dtype=_I64,
            distribution=_TOKENS,
        ),
        "target_predict": TensorSpec(
            description="The target's argmax at each verified token.",
            shape=("n_reqs", "width"),
            dtype=_I64,
            distribution=_TOKENS,
        ),
        "seq_lens": TensorSpec(
            description="Each request's length before the step.",
            shape=("n_reqs",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi=_INT32_MAX),
        ),
        "verify_lens": TensorSpec(
            description="Each request's verified tokens, 0 for a padded row.",
            shape=("n_reqs",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi="width"),
        ),
        "gate": TensorSpec(
            description="Whether the step commits: 0 or 1.",
            shape=(1,),
            dtype=_I32,
            distribution=IntRangeDistribution(lo=0, hi=1),
        ),
        "req_pool_indices": TensorSpec(
            description="Each request's slot.",
            shape=("n_reqs",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
        ),
        "history": TensorSpec(
            description="The engram history: each slot's last tokens, oldest first.",
            shape=("n_history_rows", "history_width"),
            dtype=_I32,
            distribution=IntRangeDistribution(lo=0, hi=_INT32_MAX),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "relay_seq_lens": TensorSpec(
            description="The future relay's sequence lengths, by slot.",
            shape=("n_slots",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi=_INT32_MAX),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "relay_tokens": TensorSpec(
            description="The future relay's bonus tokens, by slot.",
            shape=("n_slots",),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi=_INT32_MAX),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "simulated_correct_len": TensorSpec(
            description="The step's simulated correct length (SGLANG_SIMULATE_ACC_LEN), every request's.",
            shape=(1,),
            dtype=_I64,
            present_when="has_simulated_correct_len",
            distribution=IntRangeDistribution(lo=0, hi="width - 1"),
        ),
    },
    outputs={
        "correct_len": _per_request("Each request's accepted drafts.", _I64),
        "bonus": _per_request("Each request's bonus token.", _I64),
        "cap_trim_lens": _per_request("Zeros: the static tail never trims.", _I32),
        "commit_lens": _per_request("Each request's committed tokens.", _I32),
        "new_seq_lens": _per_request("Each request's length after the step.", _I64),
        "out_tokens": TensorSpec(
            description="Each request's accepted drafts, its bonus, then zeros.",
            shape=("n_reqs", "width"),
            dtype=_I64,
            error_bounds=_EXACT,
        ),
        "gated_commit_lens": _per_request("The committed tokens the draft KV commit stores.", _I32),
        "block_accept_lens": _per_request("The committed tokens, for the post-forward graph.", _I32),
    },
    layout_variants=_ROW_MAJOR,
    reference=VerifyTailReference(),
    baseline=VerifyTailBaseline(),
)

CONTRACTS = (DSPARK_SHARD_ARGMAX, DSPARK_VERIFY_TAIL)

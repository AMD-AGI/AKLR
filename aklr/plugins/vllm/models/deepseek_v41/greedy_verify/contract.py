# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The verify tail of a DSpark step whose requests are all greedy, on a vocabulary split over the TP ranks, as vLLM
0.35.0 runs it from the target's logits to the drafter (``GPUModelRunner.sample``'s rejection sampling,
``_get_num_drafted_and_verified`` and ``postprocess_sampled``).

vLLM gathers every rank's logits columns on every rank and verifies each request on the whole vocabulary; a greedy
request only reads each row's argmax there. Here a rank takes its own columns: the row argmax of the whole
vocabulary is the best of the ranks' bests, and every rank then verifies, counts and writes the request state as
vLLM does, alike. It has ``ranks="tp_size"``: every rank of torch.distributed's default group calls it once a step,
rank r on the columns [r * n_cols, (r + 1) * n_cols) of the vocabulary."""

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    BoundedCuSeqlensDistribution,
    CuSeqlensDistribution,
    DrawnIntRangeDistribution,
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
from aklr.plugins.vllm.models.deepseek_v41.greedy_verify.baseline import GreedyVerifyBaseline
from aklr.plugins.vllm.models.deepseek_v41.greedy_verify.reference import GreedyVerifyReference

__all__ = ["CONTRACTS", "DEEPSEEK_V41_GREEDY_VERIFY"]

_BF16 = DTypeSpec(any_of=(DType.BFLOAT16,))
_FP32 = DTypeSpec(any_of=(DType.FLOAT32,))
_I32 = DTypeSpec(any_of=(DType.INT32,))
_I64 = DTypeSpec(any_of=(DType.INT64,))
_EXACT = ToleranceBound(absolute_tolerance=0, relative_tolerance=0)
# positions and lengths a request reaches
_MAX_POSITION = 2**30


def _step(description, shape, dtype, distribution, **kwargs):
    """A per-call input every rank of the group passes alike: the step's metadata and the request state."""
    return TensorSpec(
        description=description, shape=shape, dtype=dtype, distribution=distribution, shared=True, **kwargs
    )


def _state(description, shape, dtype, distribution):
    """Request state the call writes as vLLM's post_update does, every rank alike."""
    return _step(description, shape, dtype, distribution, mutable=True, error_bounds=_EXACT)


def _out(description, shape, dtype):
    return TensorSpec(description=description, shape=shape, dtype=dtype, error_bounds=_EXACT)


DEEPSEEK_V41_GREEDY_VERIFY = OpContract(
    contract_id="deepseek_v41_greedy_verify@1.0",
    description=(
        "A DSpark verify step of greedy requests on the vocabulary split over the TP group, every request's rows "
        "cu_num_logits[r] .. cu_num_logits[r + 1] - 1 of logits, its last one the bonus row. A row's token is the "
        "lowest column of its largest value among the ranks' columns side by side, cut to vocab, compared in "
        "float32, NaN as -inf. Request r of slot s = idx_mapping[r], its row t = cu_num_logits[r] + i verifying "
        "draft i: the draft is input_ids[logits_indices[t + 1]], none (-1) where positions[logits_indices[t + 1]] - "
        "(i + 1) < prefill_len[s]; with rates (synthetic acceptance) it is accepted where it is one and u < rates[i], "
        "u = max(tl.rand(seeds[s], positions[logits_indices[t]]), 4.6566127342e-10) (Triton's Philox 4x32-10, as "
        "vLLM's tl_rand32), else where it is the row's token. Verification stops at the first draft not accepted, "
        "whose row's token is sampled in its place; with every draft accepted the bonus row's token follows. "
        "num_sampled is the accepted drafts plus one, num_rejected the request's rows less that, both 0 where "
        "seq_lens[r] < prefill_len[s] (a chunk of a prefill); sampled holds the sampled tokens, then -1. "
        "num_drafted counts the slot's draft_tokens other than -1, num_verified is the smaller of that and the "
        "request's rows less one. Then vLLM's post_update on the slot: with L = total_len[s], the sampled tokens "
        "go to all_token_ids[s, L ..] and are counted one by one in output_bin_counts[s], the last one to "
        "last_sampled_tokens[s], total_len[s] grows by num_sampled, num_computed_tokens[s] by the request's query "
        "length (query_start_loc) less num_rejected."
    ),
    op_type="greedy_verify",
    axes={
        "n_reqs": axis("Requests verified.", 1, 1024, is_var=True),
        "n_offsets": axis("Offsets of the requests' rows: requests + 1.", 2, 1025, is_var=True),
        "n_logits": axis(
            "Logit rows: every request's drafts' rows and its bonus row.", 1, 16384, is_var=True
        ),
        "n_tokens": axis(
            "Rows of the step's input ids and positions (padded).", 1, 2**17, is_var=True, any_size=True
        ),
        "n_slots": axis("Request slots of the request state.", 1, 4096, is_var=True, any_size=True),
        "max_len": axis("Tokens a slot's history holds.", 64, 2**24, is_var=True, any_size=True),
        "n_cols": axis("Columns of a rank's shard of the vocabulary.", 64, 2**20),
        "vocab": axis("The columns verified, of every rank's side by side.", 64, 2**24),
        "n_steps": axis("Draft tokens a request at most.", 1, 16),
        "n_sampled_cols": derived_axis("Tokens a request samples at most.", "n_steps + 1"),
    },
    attrs={
        "synthetic": attr(
            "Whether drafts are accepted at synthetic rates (rates), else where they are the target's token.",
            True,
            False,
            default=True,
        ),
        "tp_size": attr("Ranks of the TP group.", 4, 2, 8, default=4, param_name="tp_size"),
    },
    constraints=(
        "n_offsets == n_reqs + 1",
        "vocab <= n_cols * tp_size",
        "vocab > n_cols * (tp_size - 1)",
        "n_reqs <= n_logits",
        "n_logits <= n_reqs * n_sampled_cols",
        "n_reqs <= n_slots",
        "n_reqs <= n_tokens",
        "max_len >= 16 * n_sampled_cols",
    ),
    inputs={
        "logits": TensorSpec(
            description="This rank's columns of the target's logits of every verified row.",
            shape=("n_logits", "n_cols"),
            dtype=_BF16,
            distribution=FiniteDistribution(),
        ),
        "idx_mapping": _step(
            "Each request's slot.",
            ("n_reqs",),
            _I64,
            IntRangeDistribution(lo=0, hi="n_slots - 1", distinct=True),
        ),
        "cu_num_logits": _step(
            "Where each request's rows start, then where the last ends.",
            ("n_offsets",),
            _I32,
            BoundedCuSeqlensDistribution(total="n_logits", max_seqlen="n_sampled_cols"),
        ),
        "logits_indices": _step(
            "Each row's token in input_ids and positions.",
            ("n_logits",),
            _I64,
            IntRangeDistribution(lo=0, hi="n_tokens - 1"),
        ),
        "input_ids": _step(
            "The step's input tokens: a request's drafts at its rows' tokens after the first.",
            ("n_tokens",),
            _I32,
            IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "positions": _step(
            "Each input token's position.", ("n_tokens",), _I64, IntRangeDistribution(lo=0, hi=_MAX_POSITION)
        ),
        "seq_lens": _step(
            "Each request's sequence length after the step.",
            ("n_reqs",),
            _I32,
            IntRangeDistribution(lo=1, hi=_MAX_POSITION),
        ),
        "query_start_loc": _step(
            "Where each request's input tokens start, then where the last ends.",
            ("n_offsets",),
            _I32,
            CuSeqlensDistribution(min_seqlen=1, total="n_tokens"),
        ),
        "prefill_len": _step(
            "Each slot's prefill length.",
            ("n_slots",),
            _I32,
            # mostly below the positions: a placeholder draft now and then
            DrawnIntRangeDistribution(lo=0, hi=_MAX_POSITION, draw_lo=0, draw_hi=2**26),
        ),
        "seeds": _step(
            "Each slot's sampling seed.", ("n_slots",), _I64, IntRangeDistribution(lo=-(2**62), hi=2**62)
        ),
        "draft_tokens": _step(
            "Each slot's draft tokens of the step before (-1: none), which num_drafted counts.",
            ("n_slots", "n_steps"),
            _I64,
            IntRangeDistribution(lo=-1, hi="vocab - 1"),
        ),
        "num_computed_tokens": _state(
            "Each slot's computed tokens.", ("n_slots",), _I32, IntRangeDistribution(lo=0, hi=_MAX_POSITION)
        ),
        "last_sampled_tokens": _state(
            "Each slot's last sampled token.",
            ("n_slots", 1),
            _I64,
            IntRangeDistribution(lo=0, hi="vocab - 1"),
        ),
        "output_bin_counts": _state(
            "Each slot's count of every token it sampled.",
            ("n_slots", "vocab"),
            _I32,
            IntRangeDistribution(lo=0, hi=2**10),
        ),
        "all_token_ids": _state(
            "Each slot's tokens.", ("n_slots", "max_len"), _I32, IntRangeDistribution(lo=0, hi="vocab - 1")
        ),
        "total_len": _state(
            "Each slot's tokens so far.",
            ("n_slots",),
            _I32,
            # drawn low: a benchmark's thousands of calls append to the same slots
            DrawnIntRangeDistribution(
                lo=0, hi="max_len - n_sampled_cols", draw_lo=0, draw_hi="max_len // 16"
            ),
        ),
        "rates": _step(
            "The synthetic acceptance rate of each draft position, given the ones before were accepted.",
            ("n_steps",),
            _FP32,
            LogUniformDistribution(log2_lo="-4", log2_hi="0"),
            present_when="synthetic",
        ),
    },
    outputs={
        "sampled": _out("Each request's sampled tokens, then -1.", ("n_reqs", "n_sampled_cols"), _I64),
        "num_sampled": _out("Each request's sampled tokens.", ("n_reqs",), _I32),
        "num_rejected": _out("Each request's rows not sampled from.", ("n_reqs",), _I32),
        "num_drafted": _out("Each request's drafted tokens.", ("n_reqs",), _I64),
        "num_verified": _out("Each request's verified drafts.", ("n_reqs",), _I64),
    },
    layout_variants=LayoutVariantsSpec(by_name={"row_major": LayoutVariant()}),
    compare=CompareSpec(determinism=DeterminismLevel.BITWISE),
    ranks="tp_size",
    reference=GreedyVerifyReference(),
    baseline=GreedyVerifyBaseline(),
)

CONTRACTS = (DEEPSEEK_V41_GREEDY_VERIFY,)

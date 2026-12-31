# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DSpark's verify step on SGLang 1.0.0's static verify graph (the routes are ``api.py``'s, a section each):

- the row argmax of verify logits whose vocabulary is split over the TP ranks (the verify logits), in
  ``torch.argmax``'s order (a NaN first, then the greater value, then the lower index): in one launch a rank whose
  ranks swap their bests themselves (``dspark_shard_argmax``);
- the tail of the static greedy epilogue after that argmax (the verify tail, SGLang's
  ``DsparkVerifyEpilogue.run_static``): the fused accept tail, the block accept lengths' copy, the engram history
  commit and the future relay's scatters, each output as SGLang's kernels write it;
- the small copies and fills between DeepSeek-V4.1-Flash's DSpark step's graph replays (the step boundary), each
  group SGLang launches one at a time in one launch: the step's results for the scheduler
  (``GenerationBatchResult.copy_to_cpu``), a DSpark draft or verify graph's replay inputs and its attention
  metadata's cache locations (``DecodeCudaGraphRunner.load_batch``), the step's simulated acceptance
  (``begin_simulated_step``) and the next step's lengths and bonus tokens off the future relay (``FutureMap``);
- all of these between a verify's replay and the next step's draft of one request, and that step's window of cache
  slots, in one launch (``dspark_step_inputs``)."""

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
    derived_axis,
)
from aklr.plugins.sglang.speculative.dspark.baseline import (
    RelayGatherBaseline,
    ReplayInputsBaseline,
    ShardArgmaxBaseline,
    SimulatedStepBaseline,
    StepInputsBaseline,
    StepResultsBaseline,
    VerifyTailBaseline,
)
from aklr.plugins.sglang.speculative.dspark.reference import (
    RelayGatherReference,
    ReplayInputsReference,
    ShardArgmaxReference,
    SimulatedStepReference,
    StepInputsReference,
    StepResultsReference,
    VerifyTailReference,
)

__all__ = [
    "CONTRACTS",
    "DSPARK_RELAY_GATHER",
    "DSPARK_REPLAY_INPUTS",
    "DSPARK_SHARD_ARGMAX",
    "DSPARK_SIMULATED_STEP",
    "DSPARK_STEP_INPUTS",
    "DSPARK_STEP_RESULTS",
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
        "Every rank k of the tensor-parallel group (torch.distributed's default group) calls the op with its own "
        "shard, columns k * n_cols on of the gathered row, and the same pad. Per row r: of the gathered row's "
        "columns below tp_size * n_cols - pad (rank k's column c at k * n_cols + c), the best (shard[r, c] as "
        "float32, k * n_cols + c) in torch.argmax's order (a NaN first, then the greater value, then the lower "
        "index); index[r] is its index, the same on every rank, and 2**31 - 1 where there is no such column. The "
        "group's calls are one sequence: every rank makes them in the same order, each after the rank's previous "
        "call is done (one stream, or graphs replayed one after another)."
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
        "pad": ScalarSpec(
            description=(
                "The gathered row's last columns past the vocabulary, the last rank's (at most n_cols of them): the "
                "same on every rank."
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
        "new_seq_lens and relay_tokens[s] = bonus. The slots are distinct but for SGLang's padded rows (verify_lens "
        "0), which may all sit at its reserved slot 0, no live row's: the relay at a slot such rows share is then "
        "unspecified (SGLang never reads its reserved slot)."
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
            description="Each request's slot: distinct, but padded rows' may all be slot 0, no live row's.",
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

# --- the copies and fills between the step's graph replays ---------------------------------------------------

# the kernels copy whatever the sizes: a schema serving one size serves them all
_REQS = axis("Requests in the step.", 1, 65536, is_var=True, any_size=True)
_TOKENS_OF_STEP = axis(
    "Tokens of the step: every request's verified tokens.", 1, 1 << 24, is_var=True, any_size=True
)
_IDS = IntRangeDistribution(lo=0, hi=_INT32_MAX)


def _ints(description: str, shape: tuple[str, ...], dtype: DTypeSpec, distribution) -> TensorSpec:
    return TensorSpec(description=description, shape=shape, dtype=dtype, distribution=distribution)


def _copied(description: str, shape: tuple[str, ...], dtype: DTypeSpec) -> TensorSpec:
    return TensorSpec(description=description, shape=shape, dtype=dtype, error_bounds=_EXACT)


DSPARK_STEP_RESULTS = OpContract(
    contract_id="dspark_step_results@1.0",
    description=(
        "A speculative decode step's results copied for the scheduler, as SGLang's "
        "GenerationBatchResult.copy_to_cpu copies them: next_token_ids_out = next_token_ids, accept_lens_out = "
        "accept_lens, block_accept_lens_out = block_accept_lens. The outputs may be pinned host memory, by its device "
        "address."
    ),
    op_type="dspark",
    axes={"n_reqs": _REQS, "n_tokens": _TOKENS_OF_STEP},
    inputs={
        "next_token_ids": _ints("The tokens each request commits, then zeros.", ("n_tokens",), _I64, _IDS),
        "accept_lens": _ints(
            "Each request's committed tokens.", ("n_reqs",), _I32, IntRangeDistribution(lo=0, hi=64)
        ),
        "block_accept_lens": _ints(
            "Each request's committed tokens, for the post-forward graph.",
            ("n_reqs",),
            _I32,
            IntRangeDistribution(lo=0, hi=64),
        ),
    },
    outputs={
        "next_token_ids_out": _copied("next_token_ids' copy.", ("n_tokens",), _I64),
        "accept_lens_out": _copied("accept_lens' copy.", ("n_reqs",), _I32),
        "block_accept_lens_out": _copied("block_accept_lens' copy.", ("n_reqs",), _I32),
    },
    layout_variants=_ROW_MAJOR,
    reference=StepResultsReference(),
    baseline=StepResultsBaseline(),
)

DSPARK_REPLAY_INPUTS = OpContract(
    contract_id="dspark_replay_inputs@1.0",
    description=(
        "A DSpark draft or target verify graph's replay inputs, as SGLang's DecodeCudaGraphRunner.load_batch writes "
        "them on DeepSeek-V4's HIP radix attention backend: graph_<x> = <x> for each of the batch's input_ids, "
        "positions, out_cache_loc, req_pool_indices and seq_lens (the graph's buffers); metadata_out_cache_loc = "
        "out_cache_loc as int32, then zeros to n_graph_tokens (the graph's raw attention metadata reads the "
        "graph's padded tokens, whose padding SGLang zeroes)."
    ),
    op_type="dspark",
    axes={
        "n_reqs": _REQS,
        "n_tokens": _TOKENS_OF_STEP,
        "n_graph_tokens": axis(
            "The graph's tokens: the step's, padded to the captured batch.",
            1,
            1 << 24,
            is_var=True,
            any_size=True,
        ),
    },
    constraints=("n_tokens <= n_graph_tokens",),
    inputs={
        "input_ids": _ints("The step's input token ids.", ("n_tokens",), _I64, _IDS),
        "positions": _ints(
            "Each token's position.", ("n_tokens",), _I64, IntRangeDistribution(lo=0, hi=1 << 20)
        ),
        "out_cache_loc": _ints("Each token's KV cache slot.", ("n_tokens",), _I64, _IDS),
        "req_pool_indices": _ints(
            "Each request's slot.", ("n_reqs",), _I64, IntRangeDistribution(lo=0, hi=65535, distinct=True)
        ),
        "seq_lens": _ints(
            "Each request's length.", ("n_reqs",), _I64, IntRangeDistribution(lo=1, hi=1 << 20)
        ),
    },
    outputs={
        "graph_input_ids": _copied("The graph's input ids: input_ids.", ("n_tokens",), _I64),
        "graph_positions": _copied("The graph's positions: positions.", ("n_tokens",), _I64),
        "graph_out_cache_loc": _copied("The graph's cache slots: out_cache_loc.", ("n_tokens",), _I64),
        "graph_req_pool_indices": _copied("The graph's request slots: req_pool_indices.", ("n_reqs",), _I64),
        "graph_seq_lens": _copied("The graph's lengths: seq_lens.", ("n_reqs",), _I64),
        "metadata_out_cache_loc": _copied(
            "The graph's attention metadata's cache slots: out_cache_loc, then zeros.",
            ("n_graph_tokens",),
            _I32,
        ),
    },
    layout_variants=_ROW_MAJOR,
    reference=ReplayInputsReference(),
    baseline=ReplayInputsBaseline(),
)

DSPARK_SIMULATED_STEP = OpContract(
    contract_id="dspark_simulated_step@1.0",
    description=(
        "A DSpark verify step's simulated acceptance (SGLANG_SIMULATE_ACC_LEN), as SGLang's "
        "TargetVerifyExecutor.begin_simulated_step fills it in: correct_len[0] = simulated_correct_len in place, "
        "seed[0] = simulated_bonus_seed."
    ),
    op_type="dspark",
    axes={},
    inputs={
        "correct_len": TensorSpec(
            description="The verify executor's simulated correct length, every request's: written in place.",
            shape=(1,),
            dtype=_I64,
            distribution=IntRangeDistribution(lo=0, hi=63),
            mutable=True,
            error_bounds=_EXACT,
        ),
        "simulated_correct_len": ScalarSpec(
            description="The step's drawn accept length less one: the drafts every request accepts.",
            dtype=DType.INT64,
            interval=(0, 63),
            default=3,
        ),
        "simulated_bonus_seed": ScalarSpec(
            description="The step's drawn seed of the simulated bonus tokens.",
            dtype=DType.INT32,
            interval=(0, _INT32_MAX),
            default=1,
        ),
    },
    outputs={
        "seed": _copied("The verify epilogue's simulated bonus seed.", (1,), _I32),
    },
    layout_variants=_ROW_MAJOR,
    reference=SimulatedStepReference(),
    baseline=SimulatedStepBaseline(),
)

DSPARK_RELAY_GATHER = OpContract(
    contract_id="dspark_relay_gather@1.0",
    description=(
        "The next step's inputs off the future relay, as SGLang's FutureMap gathers them for a DSpark decode "
        "(resolve_seq_lens_cpu without a host copy, then _resolve_spec_extras for a draft input of bonus tokens "
        "alone): seq_lens = new_seq_lens[future_indices], bonus_tokens = output_tokens[future_indices]."
    ),
    op_type="dspark",
    axes={
        "n_reqs": _REQS,
        "n_slots": axis("Request slots of the future relay.", 1, 1 << 24, is_var=True, any_size=True),
    },
    constraints=("n_reqs <= n_slots",),
    inputs={
        "future_indices": _ints(
            "Each request's slot in the relay.",
            ("n_reqs",),
            _I64,
            IntRangeDistribution(lo=0, hi="n_slots - 1"),
        ),
        "new_seq_lens": _ints(
            "The relay's lengths, by slot.", ("n_slots",), _I64, IntRangeDistribution(lo=1, hi=_INT32_MAX)
        ),
        "output_tokens": _ints("The relay's bonus tokens, by slot.", ("n_slots",), _I64, _IDS),
    },
    outputs={
        "seq_lens": _copied("Each request's length.", ("n_reqs",), _I64),
        "bonus_tokens": _copied("Each request's bonus token.", ("n_reqs",), _I64),
    },
    layout_variants=_ROW_MAJOR,
    reference=RelayGatherReference(),
    baseline=RelayGatherBaseline(),
)

_WIDTH = "width"
_DRAFT = "n_draft_tokens"

DSPARK_STEP_INPUTS = OpContract(
    contract_id="dspark_step_inputs@1.0",
    description=(
        "All that SGLang launches between a target verify's replay and the draft's replay of the next DSpark step of "
        "one request, and between that draft and its target verify, on DeepSeek-V4's HIP radix backend. The "
        "finished step's results are copied as dspark_step_results copies them, then results_done = ticket: "
        "whoever sees the ticket sees the copies (the outputs of both may be pinned host memory, by its device "
        "address). With s = future_indices[0]: seq_lens = new_seq_lens[s], bonus_tokens = output_tokens[s]; the "
        "window's positions[j] = seq_lens + j and cache_loc[j] = req_to_token[req_pool_indices[0], seq_lens + j] for "
        "j < width; draft_ids[0] = bonus_tokens, in place. The replays' inputs: draft_input_ids = draft_ids, "
        "draft_positions, draft_cache_loc and draft_metadata_cache_loc (int32) the window's first n_draft_tokens, "
        "graph_req_pool_indices and graph_seq_lens (the two graphs share them) the request's slot and length, "
        "verify_positions, verify_cache_loc and verify_metadata_cache_loc (int32) the whole window. "
        "correct_len[0] = simulated_correct_len and seed[0] = simulated_bonus_seed are dspark_simulated_step's."
    ),
    op_type="dspark",
    axes={
        "n_result_reqs": axis("Requests of the finished step.", 1, 65536, is_var=True, any_size=True),
        "n_result_tokens": axis("Tokens of the finished step.", 1, 1 << 24, is_var=True, any_size=True),
        "n_draft_tokens": axis("Tokens of the draft's block: the anchor and the masks after it.", 1, 63),
        "width": derived_axis("Tokens the request verifies: its anchor and drafts.", "n_draft_tokens + 1"),
        "n_slots": axis("Request slots of the future relay.", 1, 1 << 24, is_var=True, any_size=True),
        "n_pool_rows": axis("Rows of req_to_token.", 1, 1 << 24, is_var=True, any_size=True),
        "row_len": axis("Positions of a row of req_to_token.", 64, 1 << 31, is_var=True, any_size=True),
    },
    inputs={
        "next_token_ids": _ints(
            "The tokens each request of the finished step commits, then zeros.",
            ("n_result_tokens",),
            _I64,
            _IDS,
        ),
        "accept_lens": _ints(
            "Its requests' committed tokens.", ("n_result_reqs",), _I32, IntRangeDistribution(lo=0, hi=64)
        ),
        "block_accept_lens": _ints(
            "Its requests' committed tokens, for the post-forward graph.",
            ("n_result_reqs",),
            _I32,
            IntRangeDistribution(lo=0, hi=64),
        ),
        "future_indices": _ints(
            "The request's slot in the relay.", (1,), _I64, IntRangeDistribution(lo=0, hi="n_slots - 1")
        ),
        "new_seq_lens": _ints(
            "The relay's lengths, by slot.",
            ("n_slots",),
            _I64,
            IntRangeDistribution(lo=0, hi="row_len - width"),
        ),
        "output_tokens": _ints("The relay's bonus tokens, by slot.", ("n_slots",), _I64, _IDS),
        "req_pool_indices": _ints(
            "The request's row of req_to_token.", (1,), _I64, IntRangeDistribution(lo=0, hi="n_pool_rows - 1")
        ),
        "req_to_token": _ints(
            "Each position's KV cache slot, by request.", ("n_pool_rows", "row_len"), _I32, _IDS
        ),
        "draft_ids": TensorSpec(
            description="The draft's block of token ids: the anchor, written here, then the masks.",
            shape=(_DRAFT,),
            dtype=_I64,
            distribution=_IDS,
            mutable=True,
            error_bounds=_EXACT,
        ),
        "ticket": ScalarSpec(
            description="What results_done says once the results are copied.",
            dtype=DType.INT64,
            interval=(0, 2**62),
            default=1,
        ),
        "simulated_correct_len": ScalarSpec(
            description="The step's drawn accept length less one.",
            dtype=DType.INT64,
            interval=(0, 63),
            default=3,
        ),
        "simulated_bonus_seed": ScalarSpec(
            description="The step's drawn seed of the simulated bonus tokens.",
            dtype=DType.INT32,
            interval=(0, _INT32_MAX),
            default=1,
        ),
    },
    outputs={
        "next_token_ids_out": _copied("next_token_ids' copy.", ("n_result_tokens",), _I64),
        "accept_lens_out": _copied("accept_lens' copy.", ("n_result_reqs",), _I32),
        "block_accept_lens_out": _copied("block_accept_lens' copy.", ("n_result_reqs",), _I32),
        "results_done": _copied("The ticket, written after the copies.", (1,), _I64),
        "seq_lens": _copied("The request's length.", (1,), _I64),
        "bonus_tokens": _copied("The request's bonus token.", (1,), _I64),
        "positions": _copied("The window's positions.", (_WIDTH,), _I64),
        "cache_loc": _copied("The window's cache slots.", (_WIDTH,), _I64),
        "draft_input_ids": _copied("The draft graph's input ids.", (_DRAFT,), _I64),
        "draft_positions": _copied("The draft graph's positions.", (_DRAFT,), _I64),
        "draft_cache_loc": _copied("The draft graph's cache slots.", (_DRAFT,), _I64),
        "draft_metadata_cache_loc": _copied("Its attention metadata's cache slots.", (_DRAFT,), _I32),
        "graph_req_pool_indices": _copied("The graphs' request slot.", (1,), _I64),
        "graph_seq_lens": _copied("The graphs' length.", (1,), _I64),
        "verify_positions": _copied("The verify graph's positions.", (_WIDTH,), _I64),
        "verify_cache_loc": _copied("The verify graph's cache slots.", (_WIDTH,), _I64),
        "verify_metadata_cache_loc": _copied("Its attention metadata's cache slots.", (_WIDTH,), _I32),
        "correct_len": _copied("The step's simulated correct length.", (1,), _I64),
        "seed": _copied("The step's simulated bonus seed.", (1,), _I32),
    },
    layout_variants=_ROW_MAJOR,
    reference=StepInputsReference(),
    baseline=StepInputsBaseline(),
)

CONTRACTS = (
    DSPARK_SHARD_ARGMAX,
    DSPARK_VERIFY_TAIL,
    DSPARK_STEP_RESULTS,
    DSPARK_REPLAY_INPUTS,
    DSPARK_SIMULATED_STEP,
    DSPARK_RELAY_GATHER,
    DSPARK_STEP_INPUTS,
)

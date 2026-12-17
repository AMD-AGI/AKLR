# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The draft Markov split's api and its vLLM route.

vLLM 0.35.0's DSpark speculator hands the draft's Markov steps to the draft model
(``DSparkDeepseekV4ForCausalLM.sample_sequential``), which on ROCm with ``--monokernel`` runs
``fused_markov.sample_sequential``: the draft LM head's logits all-gathered over the TP group, then a launch a step
over the whole vocabulary on every rank, the whole of markov_w2 read at each. The route serves that call with the op:
each rank keeps its LM head columns (the logits processor's ``skip_gather``), and one launch a rank runs every step on
them, the ranks exchanging only their bests inside it. Up to the requests vLLM's fused steps take on gfx950
(``fused_markov.MAX_ROWS_GFX950``), a step's tokens and the cache rows vLLM reads are vLLM's bit for bit: the op's
kernel runs vLLM's fused step on each block of a rank's columns.

For more requests vLLM's fused steps decline, and the speculator runs its own loop (``_sample_markov_chain``) on the
gathered logits, each step's bias a hipBLASLt GEMM (``dispatch_unquantized_gemm``). The route serves those steps with
the op too, where nothing but the request count stands in the way of vLLM's fused steps. A GEMM's float32 sums have no
fixed order (they change with its shape and the library's choice of kernel), so vLLM's bits are no target there: the
op's tokens and cache rows are judged by the op's contract, the reference's check on the very call. Each step's token,
the previous one being the call's own, must be a largest score of its step within what the bf16 roundings of the
bias and of the logit move a score (a tie within that bound passes); each cache row vLLM reads (a sampled request's
whole row, this rank's columns of a greedy one's) must be the step's logits within those roundings; a cache row no
request writes must be as it was.

The kernel waits inside itself on every other rank of the TP group, so every decision reads only what is the same on
every rank (the draft's configuration, the request count, whether a graph is being captured) and verdicts the ranks
agree on over the TP group: the dispatcher's (``ranks.agreed``), the peer memory's setup (``ranks.group``), and a
request count's first eager call. That call runs the op, then, up to the fused steps' requests, vLLM's fused steps on
the same step, comparing the tokens and the cache rows vLLM reads bit for bit; past them it gathers every rank's
columns of the step's logits over the TP group, runs the reference's check on the op's tokens and cache rows, and
returns vLLM's False, so that the speculator's loop runs the step. Either way vLLM's tokens and cache rows stand at
that call. A request count without a verdict is captured into a graph with vLLM's steps. Anything else is vLLM's:
``AKLR_DISABLE=deepseek_v41_draft_markov_split@1.0`` hands every call back.

Once a request count's check agreed, its steps take their columns of the draft's base logits from the draft head
(``draft_head.logits``: the gather, the final norm and an FP8 copy of the LM head in one launch) where it serves
them, else from vLLM's head: the check itself runs on vLLM's head, and asks the draft head once after it, at an
eager call."""

from __future__ import annotations

import logging
import weakref
from types import SimpleNamespace

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.deepseek_v41.draft_head import api as draft_head
from aklr.plugins.vllm.models.deepseek_v41.draft_markov_split.contract import DEEPSEEK_V41_DRAFT_MARKOV_SPLIT

__all__ = ["deepseek_v41_draft_markov_split", "forget"]

_LOGGER = logging.getLogger(__name__)
_WHAT = "DeepSeek-V4.1 draft Markov split"
_ID = DEEPSEEK_V41_DRAFT_MARKOV_SPLIT.contract_id
_SEEN: set[str] = set()
# the group state by (device, the serving kernel's package), None where the ranks agreed it cannot be set up
_GROUPS: dict[tuple[torch.device, str], object | None] = {}
# the dispatcher's agreed verdict by (device, capturing, requests)
_VERDICTS: dict[tuple, tuple[FallbackReason | None, str | None]] = {}
# the first eager call's agreed verdict by (device, requests): the op's tokens and cache rows against vLLM's, or past
# vLLM's fused steps against the op's contract
_CHECKED: dict[tuple[torch.device, int], bool] = {}
# the op's parameters, in order
_NAMES = (
    "logits",
    "embed_weight",
    "proj_weight",
    "input_ids",
    "anchor_idx",
    "slots",
    "positions",
    "temperature",
    "seeds",
    "cache",
)
# a speculator -> what the op reads of its draft, or why its draft is not the op's
_DRAFTS: weakref.WeakKeyDictionary[object, SimpleNamespace | str] = weakref.WeakKeyDictionary()


@api(DEEPSEEK_V41_DRAFT_MARKOV_SPLIT)
def deepseek_v41_draft_markov_split(
    logits,
    embed_weight,
    proj_weight,
    input_ids,
    anchor_idx,
    slots,
    positions,
    temperature,
    seeds,
    cache,
    tp_size=4,
    tokens=None,
): ...


def forget() -> None:
    """Forget what the route agreed and set up in this process: the next step agrees anew. For a model reloaded in
    the process and for tests, never under a running step."""
    ranks.forget(_GROUPS)
    for state in (_SEEN, _VERDICTS, _CHECKED):
        state.clear()
    _DRAFTS.clear()
    draft_head.forget()


def _once(reason: str) -> None:
    """Log each distinct reason the route hands the steps back to vLLM, once per process."""
    if reason not in _SEEN:
        _SEEN.add(reason)
        _LOGGER.debug("aklr %s runs vLLM's steps: %s", _WHAT, reason)


def _draft(spec) -> SimpleNamespace | str:
    """What the op reads of the speculator's draft, else why its steps are not the op's: from its modules and
    configuration alone, the same on every rank."""
    if spec not in _DRAFTS:
        _DRAFTS[spec] = _judge(spec)
    return _DRAFTS[spec]


def _judge(spec) -> SimpleNamespace | str:
    from vllm.distributed import get_tp_group
    from vllm.models.deepseek_v41.amd import ops

    model = spec.model
    head, processor = model.lm_head, model.logits_processor
    markov = model.model.markov_head
    tp = get_tp_group()
    n_cols = head.num_embeddings_per_partition
    checks = (
        # gfx942's draft LM head pads its rows into another GEMM (ops.enabled()); the op takes gfx950's
        ("not vLLM's fused steps on gfx950", not ops.monokernel_cdna3_or_4() or ops.enabled()),
        ("one TP rank", tp.world_size < 2),
        ("an LM head not split over the TP group", head.tp_size != tp.world_size),
        # the ranks' columns side by side are the vocabulary, in order, with no padding between
        (
            "a padded or partial vocabulary",
            head.org_vocab_size != n_cols * tp.world_size
            or processor.org_vocab_size != head.org_vocab_size
            or markov.markov_w2.weight.shape[0] != head.org_vocab_size,
        ),
        (
            "logits scaled, capped or given",
            processor.soft_cap is not None or processor.scale != 1.0 or processor.logits_as_input,
        ),
        (
            "greedy drafts or a batch-sharded cache",
            spec.draft_logits is None or spec.draft_logits.row_mapping is not None,
        ),
        ("float64 Gumbel noise", bool(spec.use_fp64_gumbel)),
    )
    failed = [name for name, bad in checks if bad]
    if failed:
        return ", ".join(failed)
    return SimpleNamespace(
        tp=tp,
        n_cols=n_cols,
        embed_weight=markov.markov_w1.weight,
        proj_weight=markov.markov_w2.weight,
        first=head.shard_indices.org_vocab_start_index,
    )


def _operands(spec, num_reqs, head_hidden, draft, fp8=False) -> tuple[tuple, dict]:
    """The op's call on vLLM's tensors: this rank's columns of the draft's base logits (with ``fp8`` the draft
    head's where it serves them, else vLLM's compute_logits with the gather left out), vLLM's buffers as its fused
    steps read them, the tokens into its draft_tokens."""
    model = spec.model
    n_spec = spec.num_speculative_steps
    num_sample = num_reqs * n_spec
    rows = spec.sample_indices[:num_sample]
    shard = draft_head.logits(model, head_hidden, rows, draft.tp.cpu_group) if fp8 else None
    if shard is None:
        shard = model.logits_processor(model.lm_head, model.model.norm(head_hidden[rows]), skip_gather=True)
    args = (
        shard.view(num_reqs, n_spec, draft.n_cols),
        draft.embed_weight,
        draft.proj_weight,
        spec.input_buffers.input_ids,
        spec._anchor_idx[:num_reqs],
        spec.sample_idx_mapping[:num_sample].view(num_reqs, n_spec),
        spec.sample_pos[:num_sample].view(num_reqs, n_spec),
        spec.temperature,
        spec.seeds,
        spec.draft_logits.values,
    )
    return args, {"tp_size": draft.tp.world_size, "tokens": spec.draft_tokens[:num_reqs]}


@vllm_route(
    "vllm.models.deepseek_v41.amd.dspark.DSparkDeepseekV4ForCausalLM.sample_sequential",
    "vllm.models.deepseek_v41.amd.ops.fused_markov.sample_sequential",
    versions=("0.35.0",),
)
def _sample_sequential(spec, num_reqs, head_hidden):
    """vLLM's fused Markov steps on a vocabulary left split over the TP ranks: one op call a rank where every rank
    serves the step, else vLLM's fused steps. Returns True, as vLLM's, once the step's tokens are written."""
    from vllm.models.deepseek_v41.amd.ops import fused_markov

    draft = _draft(spec)
    if isinstance(draft, str):
        _once(draft)
        return FallbackReason.OUT_OF_CONTRACT
    # vLLM's other reasons to run its loop, asked of a request count its fused steps take: more requests are the
    # wide kernel's
    why = fused_markov._why_not(spec, min(num_reqs, fused_markov.MAX_ROWS_GFX950))
    if why is not None:
        _once(f"vLLM's fused steps decline: {why}")
        return FallbackReason.OUT_OF_CONTRACT
    device = head_hidden.device
    capturing = torch.cuda.is_current_stream_capturing()
    checked = (device, num_reqs)
    verdict = _CHECKED.get(checked)
    if verdict is False or (capturing and verdict is None):
        # without a verdict a graph is being captured: its replays run no check, so it keeps vLLM's steps
        _once(
            f"{num_reqs} requests: the first call's check {'failed' if verdict is False else 'is still to run'}"
        )
        return FallbackReason.INACCURATE if verdict is False else FallbackReason.NOT_WARMED
    key = (device, capturing, num_reqs)
    if _VERDICTS.get(key, (None,))[0] is not None:
        return _VERDICTS[key][0]
    args, kwargs = _operands(spec, num_reqs, head_hidden, draft, fp8=verdict is True)
    reason, package = ranks.agreed(
        deepseek_v41_draft_markov_split, args, kwargs, key, draft.tp.cpu_group, _VERDICTS
    )
    if reason is not None:
        _once(f"the dispatcher's verdict at {num_reqs} requests: {reason.value}")
        return reason
    group = ranks.group(device, package, _GROUPS, _WHAT, _ID)
    if group is None:
        _once("the peer memory could not be set up")
        return FallbackReason.OUT_OF_CONTRACT
    if verdict is None:
        first_call = _first_call if num_reqs <= fused_markov.MAX_ROWS_GFX950 else _first_loop_call
        return first_call(spec, num_reqs, head_hidden, draft, group, args, kwargs)
    ranks.served(deepseek_v41_draft_markov_split, args, kwargs, _WHAT, _ID)
    return True


def _first_call(spec, num_reqs, head_hidden, draft, group, args, kwargs):
    """A request count's first eager call: the op, then vLLM's fused steps on the same step, whose tokens and cache
    stand; the request count is the op's from then on where, on every rank, the tokens are the same and so are the
    cache rows vLLM reads (a sampled request's whole rows, this rank's columns of a greedy one's)."""
    ranks.served(deepseek_v41_draft_markov_split, args, kwargs, _WHAT, _ID)
    slots, cache, tokens = args[5], args[9], kwargs["tokens"]
    ours_tokens = tokens.clone()
    ours_rows = cache[slots.clamp_min(0), torch.arange(slots.shape[1], device=slots.device)].clone()
    theirs = original(_sample_sequential)(spec, num_reqs, head_hidden)
    rows = cache[slots.clamp_min(0), torch.arange(slots.shape[1], device=slots.device)]
    sampled = (spec.temperature[slots.clamp_min(0)] != 0) & (slots >= 0)
    lo = draft.tp.rank_in_group * draft.n_cols
    same = (ours_rows.view(torch.int16) == rows.view(torch.int16)) | (slots < 0)[..., None]
    own = same[..., lo : lo + draft.n_cols].all(-1)
    agrees = (
        draft.first == lo
        and torch.equal(ours_tokens, tokens)
        and bool(torch.where(sampled, same.all(-1), own).all())
    )
    agreed = ranks.all_ranks(agrees, group.cpu_group)
    _CHECKED[(head_hidden.device, num_reqs)] = agreed
    if agreed:
        # the draft head's copy is made and its call warmed at an eager call, for the graphs captured next
        rows = spec.sample_indices[: num_reqs * spec.num_speculative_steps]
        draft_head.logits(spec.model, head_hidden, rows, draft.tp.cpu_group)
    # the verdict is every rank's: TP rank 0 says it, as a warning so that it shows at any vLLM log level
    if draft.tp.rank_in_group == 0:
        _LOGGER.warning(
            "aklr %s serves the draft's Markov steps of %d requests"
            if agreed
            else "aklr %s: the tokens or draft logits of %d requests differ from vLLM's fused steps on some TP rank; "
            "they stay with vLLM",
            _WHAT,
            num_reqs,
        )
    return theirs


def _first_loop_call(spec, num_reqs, head_hidden, draft, group, args, kwargs):
    """A request count's first eager call past vLLM's fused steps: the op, judged by the op's contract (the reference's
    check) on every rank's columns of the step's logits, gathered over the TP group; then vLLM's False, so that the
    speculator's loop runs the step and its tokens and cache stand. The request count is the op's from then on where
    the check passed on every rank. The reference reads the slots the step writes, the rows of the others are compared
    whole, bit for bit."""
    logits, slots, temperature, seeds, cache = args[0], args[5], args[7], args[8], args[9]
    before = cache.clone()
    ranks.served(deepseek_v41_draft_markov_split, args, kwargs, _WHAT, _ID)
    gathered = draft.tp.all_gather(logits, -1)
    rank, n_cols = draft.tp.rank_in_group, draft.n_cols
    try:
        # the step's slots, renumbered in order; slot 0 is among them so that none is empty
        used = torch.unique(slots.clamp_min(0))
        local = torch.where(slots >= 0, torch.searchsorted(used, slots.clamp_min(0)), -1)
        call = dict(zip(_NAMES, args))
        call.update(slots=local, temperature=temperature[used], seeds=seeds[used], cache=before[used])
        calls = [
            {**call, "logits": gathered[..., p * n_cols : (p + 1) * n_cols]}
            for p in range(draft.tp.world_size)
        ]
        reference = DEEPSEEK_V41_DRAFT_MARKOV_SPLIT.reference
        failures = dict(reference.check({"tokens": kwargs["tokens"], "cache": cache[used]},
                                        reference.reference(calls, rank), None))  # fmt: skip
        others = torch.ones(cache.shape[0], dtype=torch.bool, device=cache.device)
        others[used] = False
        if not torch.equal(cache[others].view(torch.int16), before[others].view(torch.int16)):
            failures["cache"] = "a cache row of a slot the step does not write was changed"
    except Exception as e:
        # a rank that cannot judge the call says no, so that the ranks still agree
        failures = {"check": repr(e)}
    del before
    agreed = ranks.all_ranks(draft.first == rank * n_cols and not failures, group.cpu_group)
    _CHECKED[(head_hidden.device, num_reqs)] = agreed
    if failures:
        _LOGGER.warning("aklr %s, %d requests, TP rank %d: %s", _WHAT, num_reqs, rank, failures)
    # the verdict is every rank's: TP rank 0 says it, as a warning so that it shows at any vLLM log level
    if rank == 0:
        _LOGGER.warning(
            "aklr %s serves the draft's Markov steps of %d requests"
            if agreed
            else "aklr %s: the tokens or draft logits of %d requests are off the op's contract on some TP rank; "
            "they stay with vLLM's loop",
            _WHAT,
            num_reqs,
        )
    return original(_sample_sequential)(spec, num_reqs, head_hidden)

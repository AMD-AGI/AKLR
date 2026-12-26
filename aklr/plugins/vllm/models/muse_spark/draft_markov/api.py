# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
import weakref
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.muse_spark.draft_markov._sampling import near_tie
from aklr.plugins.vllm.models.muse_spark.draft_markov.contract import (
    MUSE_SPARK_DRAFT_MARKOV_FINISH,
    MUSE_SPARK_DRAFT_MARKOV_ROUND,
)

__all__ = ["muse_spark_draft_markov_finish", "muse_spark_draft_markov_round"]

_LOGGER = logging.getLogger(__name__)

# a speculator -> requests -> None where the ranks agreed, at that request count's first call, that the
# sharded rounds are vLLM's loop, else why the request count stays vLLM's; absent until that call
_VERDICTS: weakref.WeakKeyDictionary[object, dict[int, FallbackReason | None]] = weakref.WeakKeyDictionary()
# a speculator -> whether its draft-to-target map sends every token to itself
_SAME_VOCABULARY: weakref.WeakKeyDictionary[object, bool] = weakref.WeakKeyDictionary()
# vLLM 0.35.0's fused Markov sampling, as the draft's ``sample_sequential`` hook names it: module and method
_FUSED = ("vllm.models.muse_spark.amd.ops.fused_markov_sampling", "MuseSparkFusedMarkov.sample")


@api(MUSE_SPARK_DRAFT_MARKOV_ROUND)
def muse_spark_draft_markov_round(
    logits,
    embed_weight,
    proj_weight,
    prev,
    slots,
    positions,
    temperature,
    seeds,
    biased,
    picked,
    candidates=None,
    multiplier=0.17677669227123260498046875,
    soft_cap=20.0,
    round_idx=1,
    first_token=25256,
    best=None,
): ...


@api(MUSE_SPARK_DRAFT_MARKOV_FINISH)
def muse_spark_draft_markov_finish(
    biased,
    slots,
    candidates,
    cache,
    picked,
    multiplier=0.17677669227123260498046875,
    soft_cap=20.0,
    out=None,
): ...


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._generate_draft",
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_sequential",
    versions=("0.35.0", "0.36.0"),
)
def _sample_sequential(self, num_reqs, head_hidden):
    """The sequential sampling of Muse Spark's DSpark draft with the vocabulary left split over the
    TP ranks. vLLM gathers the draft LM head's columns on every rank and every rank then runs every
    Markov round on the whole vocabulary: the same work on each rank, and the whole Markov
    projection read every round. Here a rank runs each round on its own columns (one op call),
    the ranks exchange only the round's best candidates, and one all-gather of the biased logits
    after the last round feeds the logits vLLM keeps for verification (one more op call).

    A rank that took this path while another did not would wait in a collective, so every decision
    reads only what the ranks have alike (the draft's configuration, the request count, whether a
    graph is being captured) and a verdict they agree on: a request count's first call asks every
    rank's dispatcher, runs both the sharded rounds and vLLM's own loop, and the ranks exchange
    whether the draft tokens agreed. Where any rank's did not, the request count stays on vLLM's
    loop on every rank."""
    same_vocabulary = _same_vocabulary(self)
    if same_vocabulary is None:
        # read from the device once, which a capture must not record
        return FallbackReason.NOT_WARMED
    draft = _sharded_draft(self) if same_vocabulary else None
    if draft is None:
        return FallbackReason.OUT_OF_CONTRACT
    verdicts = _VERDICTS.setdefault(self, {})
    if num_reqs not in verdicts:
        if torch.cuda.is_current_stream_capturing():
            # the first call is checked against vLLM's, which a capture must not record
            return FallbackReason.NOT_WARMED
        declined = verdicts[num_reqs] = _first_call(self, num_reqs, head_hidden, draft)
        if declined is not None and draft.tp.rank_in_group == 0:
            # once a request count: the reason is the same on every rank
            _LOGGER.warning(
                "aklr Muse Spark draft rounds stay vLLM's at %d requests: %s", num_reqs, declined.value
            )
        # vLLM's loop ran last: its tokens and logits stand
        return None
    declined = verdicts[num_reqs]
    if declined is not None:
        return declined
    _rounds(self, num_reqs, head_hidden, draft)
    return None


def _same_vocabulary(speculator) -> bool | None:
    """Whether the draft samples as the rounds state it: through a draft-to-target map that sends every token
    of the target's vocabulary to itself. Muse Spark's released draft carries such a map (all zeros): vLLM then
    scatters a round's transformed logits into a buffer of the cache's dtype and samples from that, which is
    the rounding the round op states. Without a map vLLM samples from the float32 logits, and a reduced or
    permuted draft vocabulary is another op: both are vLLM's. None where the map is still to be read from the
    device while a graph is being captured."""
    index = speculator._d2t_scatter_index
    if index is None:
        return False
    same = _SAME_VOCABULARY.get(speculator)
    if same is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        tokens = torch.arange(index.numel(), device=index.device, dtype=index.dtype)
        same = index.numel() == speculator.vocab_size and torch.equal(index, tokens)
        _SAME_VOCABULARY[speculator] = same
    return same


def _transform(model) -> tuple[float, float | None] | None:
    """The draft's output transform, (multiplier, soft cap), or None for a draft that states none. vLLM 0.34.0's
    draft states the two (``output_logit_transform_params``); vLLM 0.35.0's keeps them beside the transform
    that reads them (``apply_output_logit_transform``: the multiplier, then the soft cap's tanh, in float32)."""
    stated = getattr(model, "output_logit_transform_params", None)
    if stated is not None:
        return stated()
    if not hasattr(model, "apply_output_logit_transform"):
        return None
    multiplier = getattr(model, "output_multiplier", None)
    return None if multiplier is None else (float(multiplier), getattr(model, "output_soft_cap_temp", None))


def _own_sampling(model) -> bool:
    """Whether the draft samples its rounds with kernels the sharded rounds do not stand in for. vLLM 0.35.0's
    fused Markov sampling (its default on gfx950) is the loop's round as one launch: still the whole Markov
    projection and the whole vocabulary on every rank, every round. The sharded rounds take its place, checked
    against it at a request count's first call as they are against the loop. Any other hook keeps its steps."""
    own = getattr(model, "sample_sequential", None)
    if own is None:
        return False
    return (getattr(own, "__module__", None), getattr(own, "__qualname__", None)) != _FUSED


def _sharded_draft(speculator) -> SimpleNamespace | None:
    """What the sharded rounds read of Muse Spark's replicated, probabilistic draft under TP, or
    None for any other: vLLM's loop then runs."""
    model = speculator.model
    transform = _transform(model)
    cache = speculator.draft_logits
    if (
        transform is None
        or getattr(model, "has_recurrent_markov_head", False)
        # a draft that samples with other kernels of its own (its whole sequential sampling, or its Markov chain
        # alone), or cannot leave its logits on the ranks
        or _own_sampling(model)
        or getattr(model, "sample_markov_chain", None) is not None
        or not hasattr(model, "compute_draft_logits_local")
        or speculator._draft_topk is not None
        # the head reads each round's embedding, and the estimator each round's logits
        or speculator.use_confidence_head
        or speculator.acceptance_estimator is not None
        or speculator.draft_watermarker is not None
        or speculator.use_fp64_gumbel
        # greedy drafts keep no logits; a batch-sharded cache maps its rows
        or cache is None
        or cache.row_mapping is not None
    ):
        return None
    multiplier, soft_cap = transform
    if soft_cap is None:
        return None
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    head, markov = model.lm_head, model.model.markov_head
    n_cols = head.num_embeddings_per_partition
    if (
        tp.world_size < 2
        or head.tp_size != tp.world_size
        # the ranks' columns side by side are the vocabulary, in order, with no padding between
        or head.org_vocab_size != n_cols * tp.world_size
        or n_cols * tp.world_size != markov.markov_w2.weight.shape[0]
    ):
        return None
    first = head.shard_indices.org_vocab_start_index
    return SimpleNamespace(
        tp=tp,
        model=model,
        n_cols=n_cols,
        first_token=first,
        embed_weight=markov.markov_w1.weight,
        # this rank's rows of the replicated projection: a view of vLLM's weight
        proj_weight=markov.markov_w2.weight.narrow(0, first, n_cols),
        scalars=dict(multiplier=float(multiplier), soft_cap=float(soft_cap)),
    )


def _operands(speculator, num_reqs, head_hidden, draft) -> SimpleNamespace:
    """The step's tensors as vLLM's _sample_sequential reads them, with the draft LM head's
    columns of this rank alone."""
    rounds = speculator.num_speculative_steps
    num_sample = num_reqs * rounds
    sample_hidden = head_hidden[speculator.sample_indices[:num_sample]]
    # vLLM 0.35.0's draft gives its LM head the hidden states in the head's dtype
    sample_hidden = sample_hidden.to(getattr(draft.model.lm_head, "params_dtype", sample_hidden.dtype))
    logits = draft.model.compute_draft_logits_local(sample_hidden).view(num_reqs, rounds, draft.n_cols)
    return SimpleNamespace(
        logits=logits,
        prev=speculator.input_buffers.input_ids[speculator._anchor_idx[:num_reqs]],
        # a request's rounds share its slot
        slots=speculator.sample_idx_mapping[:num_sample].view(num_reqs, rounds)[:, 0].contiguous(),
        positions=speculator.sample_pos[:num_sample].view(num_reqs, rounds),
        biased=torch.empty_like(logits),
        picked=torch.empty((num_reqs, rounds), dtype=torch.int64, device=logits.device),
    )


def _rounds(speculator, num_reqs, head_hidden, draft, x=None):
    """The sharded rounds; the ranks' biased logits side by side and the step's tensors."""
    tp, rounds = draft.tp, speculator.num_speculative_steps
    x = x or _operands(speculator, num_reqs, head_hidden, draft)
    candidates = None
    for round_idx in range(rounds):
        best = _served(
            muse_spark_draft_markov_round(
                x.logits,
                draft.embed_weight,
                draft.proj_weight,
                x.prev,
                x.slots,
                x.positions,
                speculator.temperature,
                speculator.seeds,
                x.biased,
                x.picked,
                candidates=candidates,
                round_idx=round_idx,
                first_token=draft.first_token,
                **draft.scalars,
            )
        )
        # a request's bests are a whole 16-byte pack
        candidates = _all_gather(tp, best.view(num_reqs, 4)).view(num_reqs, 2 * tp.world_size, 2)
    gathered = _all_gather(tp, x.biased.view(num_reqs * rounds, draft.n_cols))
    gathered = gathered.view(num_reqs, rounds, draft.n_cols * tp.world_size)
    _served(
        muse_spark_draft_markov_finish(
            gathered,
            x.slots,
            candidates,
            speculator.draft_logits.values,
            x.picked,
            out=speculator.draft_tokens[:num_reqs],
            **draft.scalars,
        )
    )
    return gathered, x


def _served(result):
    """An op's result once the ranks agreed to launch: the others are already in their collective."""
    if isinstance(result, FallbackReason):
        raise RuntimeError(
            f"aklr: a rank of Muse Spark's sharded draft rounds cannot fall back alone ({result})"
        )
    return result


def _first_call(speculator, num_reqs, head_hidden, draft) -> FallbackReason | None:
    """Why this request count stays vLLM's, or None where every rank's dispatcher serves the rounds and the
    finish and, having run them and then vLLM's own loop on the same step, agrees on the draft tokens."""
    tp = draft.tp
    x = _operands(speculator, num_reqs, head_hidden, draft)
    declined = _first_reason(_declined(speculator, num_reqs, draft, x), tp.cpu_group)
    if declined is None:
        gathered, _ = _rounds(speculator, num_reqs, head_hidden, draft, x)
        ours = speculator.draft_tokens[:num_reqs].clone()
    original(_sample_sequential)(speculator, num_reqs, head_hidden)
    if declined is None:
        theirs = speculator.draft_tokens[:num_reqs]
        agrees = _agrees(ours, theirs, gathered, x, speculator, draft)
        if not _all_ranks(agrees, tp.cpu_group):
            declined = FallbackReason.INACCURATE
    return declined


def _declined(speculator, num_reqs, draft, x) -> FallbackReason | None:
    """Why this rank's dispatcher declines a round without candidates, one with, or the finish, or None where
    it takes all three: asked before any rank launches, with the shapes and dtypes alone of what the rounds
    produce."""
    world, rounds = draft.tp.world_size, speculator.num_speculative_steps
    candidates = x.logits.new_empty((num_reqs, 2 * world, 2), dtype=torch.float32)
    gathered = x.logits.new_empty((num_reqs, rounds, draft.n_cols * world))
    round_operands = (
        x.logits,
        draft.embed_weight,
        draft.proj_weight,
        x.prev,
        x.slots,
        x.positions,
        speculator.temperature,
        speculator.seeds,
        x.biased,
        x.picked,
    )
    position = dict(round_idx=1, first_token=draft.first_token)
    reasons = (
        muse_spark_draft_markov_round.fallback_reason(*round_operands, **position, **draft.scalars),
        muse_spark_draft_markov_round.fallback_reason(
            *round_operands, candidates=candidates, **position, **draft.scalars
        ),
        muse_spark_draft_markov_finish.fallback_reason(
            gathered,
            x.slots,
            candidates,
            speculator.draft_logits.values,
            x.picked,
            out=speculator.draft_tokens[:num_reqs],
            **draft.scalars,
        ),
    )
    return next((reason for reason in reasons if reason is not None), None)


def _agrees(ours, theirs, gathered, x, speculator, draft) -> bool:
    """Whether the sharded rounds' tokens are vLLM's. A request whose tokens part at some round
    still agrees where the two tokens' scores of that round, by the rounds' own biased logits,
    are within the rounding of a bias sum: vLLM's GEMM and the round's kernel may round a bias
    to neighbouring bf16 values. The rounds after that started from another token and say nothing."""
    differs = ours != theirs
    for request in differs.any(dim=1).nonzero()[:, 0].tolist():
        round_idx = int(differs[request].int().argmax())
        slot = int(x.slots[request])
        if not near_tie(
            gathered[request, round_idx],
            torch.stack((ours[request, round_idx], theirs[request, round_idx])),
            temperature=speculator.temperature[slot] if slot >= 0 else None,
            seed=speculator.seeds[slot] if slot >= 0 else None,
            round_idx=round_idx,
            position=x.positions[request, round_idx],
            **draft.scalars,
        ):
            return False
    return True


def _all_gather(tp, shard):
    """The ranks' shards side by side along the last dim: aiter's all-gather where vLLM's TP
    communicator has it for the shard (it reads a captured graph's shard in place, where vLLM's TP
    all-gather stages it through a copy), else vLLM's."""
    comm = getattr(tp, "device_communicator", None)
    aiter = getattr(comm, "aiter_ar_comm", None)
    if (
        aiter is not None
        and getattr(comm, "use_aiter_tp_all_gather", False)
        and aiter.should_custom_ag(shard)
    ):
        out = aiter.custom_all_gather(shard, dim=-1)
        if out is not None:
            return out
    return tp.all_gather(shard, -1)


def _first_reason(declined: FallbackReason | None, cpu_group) -> FallbackReason | None:
    """The lowest rank's reason among the ranks of ``cpu_group`` (None: this rank alone) that declined, the
    same on every rank, or None where none did; every rank calls it at the same point."""
    if cpu_group is None:
        return declined
    reasons = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(reasons, None if declined is None else declined.value, group=cpu_group)
    return next((FallbackReason(reason) for reason in reasons if reason is not None), None)


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls
    it at the same point."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)

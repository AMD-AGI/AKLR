# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The Markov rounds of Kimi-K3's and K3.1's DSpark drafts on vLLM 0.35.0 under TP, with the vocabulary left split
over the ranks. vLLM gathers the draft LM head's columns on every rank and every rank then runs every Markov round
on the whole vocabulary. Here a rank runs each round on its own columns (one op call), the ranks exchange only the
round's best candidates, and one all-gather of the biased logits after the last round feeds the logits vLLM keeps
for verification (one more op call).

vLLM's ``DSparkSpeculator._sample_sequential`` asks the draft model's ``sample_sequential`` before its own loop.
vLLM 0.35.0's draft of these models has none, so the route on ``load_draft_model`` gives the loaded draft this one."""

from __future__ import annotations

import functools
import logging
import weakref
from types import SimpleNamespace

import torch
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.aside import is_standing_aside
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.kimi_k3.kimi_draft_markov.contract import (
    KIMI_K3_DRAFT_MARKOV_FINISH,
    KIMI_K3_DRAFT_MARKOV_ROUND,
)
from aklr.plugins.vllm.models.kimi_k3.kimi_draft_markov.reference import near_tie

__all__ = ["kimi_k3_draft_markov_finish", "kimi_k3_draft_markov_round"]

_LOGGER = logging.getLogger(__name__)

# vLLM 0.35.0's draft of Kimi-K3 and K3.1. It has no output transform, no draft-to-target map and no Markov
# sampling of its own, and its draft logits are its logits processor over the LM head
_K3_DRAFT = ("vllm.models.kimi_k3.nvidia.dspark_mla", "K3DSparkForCausalLM")
# a speculator -> requests -> None where the ranks agreed, at that request count's first call, that the
# sharded rounds are vLLM's loop, else why the request count stays vLLM's; absent until that call
_VERDICTS: weakref.WeakKeyDictionary[object, dict[int, FallbackReason | None]] = weakref.WeakKeyDictionary()
# a speculator -> the reasons its draft stays vLLM's already logged
_REFUSED: weakref.WeakKeyDictionary[object, set[str]] = weakref.WeakKeyDictionary()
# the speculators running vLLM's own loop to hold the rounds to: their draft's sample_sequential declines
_CHECKING: weakref.WeakSet = weakref.WeakSet()


@api(KIMI_K3_DRAFT_MARKOV_ROUND)
def kimi_k3_draft_markov_round(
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
    round_idx=1,
    first_token=0,
    best=None,
): ...


@api(KIMI_K3_DRAFT_MARKOV_FINISH)
def kimi_k3_draft_markov_finish(biased, slots, candidates, cache, picked, out=None): ...


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.speculator.DraftModelSpeculator.load_model",
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator.load_draft_model",
    versions=("0.35.0",),
)
def _load_draft_model(self, target_model, target_attn_layer_names):
    """vLLM's DSpark draft model, on Kimi-K3 and K3.1 with the sharded rounds as its ``sample_sequential``. A draft
    that has a sampling of its own keeps it, and so does vLLM where its batch-sharded sampling is on: that takes
    no draft with one."""
    model = original(_load_draft_model)(self, target_model, target_attn_layer_names)
    kind = type(model)
    if (kind.__module__, kind.__qualname__) != _K3_DRAFT or hasattr(model, "sample_sequential"):
        return model
    from vllm.v1.worker.gpu.sample.batch_shard import batch_sharded_sampling_enabled

    if batch_sharded_sampling_enabled(self.vllm_config, target_model):
        _refuse(self, "batch-sharded sampling is enabled")
    else:
        model.sample_sequential = _sample_sequential
    return model


def _sample_sequential(speculator, num_reqs, head_hidden) -> bool:
    """The draft's ``sample_sequential``: True where the step's draft tokens and the logits vLLM verifies against are
    written, False where vLLM's loop is to write them.

    A rank that took the sharded rounds while another did not would wait in a collective, so every decision
    reads only what the ranks have alike (the draft's configuration, the request count, whether a graph is being
    captured) and a verdict they agree on: a request count's first call asks every rank's dispatcher, runs both
    the sharded rounds and vLLM's own loop, and the ranks exchange whether the draft tokens agreed. Where any
    rank's did not, the request count stays on vLLM's loop on every rank."""
    if speculator in _CHECKING or is_standing_aside():
        return False
    draft = _split_draft(speculator)
    if draft is None:
        return False
    verdicts = _VERDICTS.setdefault(speculator, {})
    if num_reqs not in verdicts:
        if torch.cuda.is_current_stream_capturing():
            # the first call is checked against vLLM's, which a capture must not record
            return False
        declined = verdicts[num_reqs] = _first_call(speculator, num_reqs, head_hidden, draft)
        if draft.tp.rank_in_group == 0:
            # once a request count: the verdict is the same on every rank
            if declined is None:
                _LOGGER.warning("aklr sharded draft rounds serve %d requests", num_reqs)
            else:
                _LOGGER.warning(
                    "aklr sharded draft rounds stay vLLM's at %d requests: %s", num_reqs, declined.value
                )
        # vLLM's loop ran last: its tokens and logits stand
        return True
    if verdicts[num_reqs] is not None:
        return False
    _rounds(speculator, num_reqs, head_hidden, draft)
    return True


def _refuse(speculator, why: str) -> None:
    """None, and ``why`` the speculator's draft stays vLLM's, logged once for it."""
    logged = _REFUSED.setdefault(speculator, set())
    if why not in logged:
        logged.add(why)
        _LOGGER.warning("aklr sharded draft rounds stay vLLM's: %s", why)


def _split_draft(speculator) -> SimpleNamespace | None:
    """What the sharded rounds read of the draft, or None where they do not state the speculator's step: vLLM's
    loop then runs."""
    model = speculator.model
    processor = model.logits_processor
    for why, refused in (
        ("a logit scale or soft cap", processor.scale != 1.0 or processor.soft_cap is not None),
        # the head reads each round's embedding, and the estimator each round's logits
        ("the confidence head", speculator.use_confidence_head),
        ("the acceptance estimator", speculator.acceptance_estimator is not None),
        ("the draft watermark", speculator.draft_watermarker is not None),
        ("fp64 Gumbel sampling", speculator.use_fp64_gumbel),
        # greedy drafts keep no logits
        ("no draft logits cache", speculator.draft_logits is None),
    ):
        if refused:
            return _refuse(speculator, why)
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
        return _refuse(
            speculator, "the LM head and the Markov projection are not one vocabulary split over the TP ranks"
        )
    # without a draft-to-target map vLLM samples over the draft's own tokens: they are the target's, all of them
    if speculator.vocab_size != n_cols * tp.world_size:
        return _refuse(speculator, "the draft's vocabulary is not the LM head's")
    first = head.shard_indices.org_vocab_start_index
    return SimpleNamespace(
        tp=tp,
        model=model,
        local_logits=functools.partial(processor, head, skip_gather=True),
        n_cols=n_cols,
        first_token=first,
        embed_weight=markov.markov_w1.weight,
        # this rank's rows of the replicated projection: a view of vLLM's weight
        proj_weight=markov.markov_w2.weight.narrow(0, first, n_cols),
    )


def _operands(speculator, num_reqs, head_hidden, draft) -> SimpleNamespace:
    """The step's tensors as vLLM's _sample_sequential reads them, with the draft LM head's
    columns of this rank alone."""
    rounds = speculator.num_speculative_steps
    num_sample = num_reqs * rounds
    sample_hidden = head_hidden[speculator.sample_indices[:num_sample]]
    # vLLM 0.35.0's draft gives its LM head the hidden states in the head's dtype
    sample_hidden = sample_hidden.to(getattr(draft.model.lm_head, "params_dtype", sample_hidden.dtype))
    logits = draft.local_logits(sample_hidden).view(num_reqs, rounds, draft.n_cols)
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
            kimi_k3_draft_markov_round(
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
            )
        )
        # a request's bests are a whole 16-byte pack
        candidates = _all_gather(tp, best.view(num_reqs, 4)).view(num_reqs, 2 * tp.world_size, 2)
    gathered = _all_gather(tp, x.biased.view(num_reqs * rounds, draft.n_cols))
    gathered = gathered.view(num_reqs, rounds, draft.n_cols * tp.world_size)
    _served(
        kimi_k3_draft_markov_finish(
            gathered,
            x.slots,
            candidates,
            speculator.draft_logits.values,
            x.picked,
            out=speculator.draft_tokens[:num_reqs],
        )
    )
    return gathered, x


def _served(result):
    """An op's result once the ranks agreed to launch: the others are already in their collective."""
    if isinstance(result, FallbackReason):
        raise RuntimeError(f"aklr: a rank of the sharded draft rounds cannot fall back alone ({result})")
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
    _CHECKING.add(speculator)
    try:
        speculator._sample_sequential(num_reqs, head_hidden)
    finally:
        _CHECKING.discard(speculator)
    if declined is None:
        theirs = speculator.draft_tokens[:num_reqs]
        agrees = _agrees(ours, theirs, gathered, x, speculator)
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
        kimi_k3_draft_markov_round.fallback_reason(*round_operands, **position),
        kimi_k3_draft_markov_round.fallback_reason(*round_operands, candidates=candidates, **position),
        kimi_k3_draft_markov_finish.fallback_reason(
            gathered,
            x.slots,
            candidates,
            speculator.draft_logits.values,
            x.picked,
            out=speculator.draft_tokens[:num_reqs],
        ),
    )
    return next((reason for reason in reasons if reason is not None), None)


def _agrees(ours, theirs, gathered, x, speculator) -> bool:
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

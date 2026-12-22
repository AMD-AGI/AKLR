# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
import weakref

import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.ergo.verify_greedy.contract import ERGO_VERIFY_BEST

__all__ = ["ergo_verify_best"]

_LOGGER = logging.getLogger(__name__)

_RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
_REQUESTS = "vllm.v1.worker.gpu.states.RequestState"
_SAMPLER = "vllm.v1.worker.gpu.sample.sampler.Sampler"
# the logits processor vLLM adds for Ergo's tokenizer (vllm.models.ergo.strict_thinking)
_STRICT_THINKING = "ErgoStrictThinkingLogitsProcessor"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"

# a runner -> verify rows -> None where the ranks agreed, at that row count's first call, that the
# sharded verify is vLLM's, else why the row count stays vLLM's; absent until that call
_VERDICTS: weakref.WeakKeyDictionary[object, dict[int, FallbackReason | None]] = weakref.WeakKeyDictionary()
# a runner -> (verify rows, tag) already warned once, to avoid repeated warning spam on dummy/capture steps
_WARNED: weakref.WeakKeyDictionary[object, set[tuple[int, str]]] = weakref.WeakKeyDictionary()
# a runner's request state -> slot -> (request id, its prompt's last token), as the runner admitted the
# request
_PROMPT_ENDS: weakref.WeakKeyDictionary[object, dict[int, tuple[str, int]]] = weakref.WeakKeyDictionary()
# a sampler -> slot -> (request id, whether the sampler does anything to the request's logits, Ergo's
# strict thinking counted only where the request reasons), as the sampler admitted the request
_PROCESSED: weakref.WeakKeyDictionary[object, dict[int, tuple]] = weakref.WeakKeyDictionary()


@api(ERGO_VERIFY_BEST)
def ergo_verify_best(logits, first_token=0, best=None): ...


@vllm_route(f"{_RUNNER}.sample_tokens", f"{_RUNNER}.sample", versions=(_ERGO_NIGHTLY,))
def _sample(self, hidden_states, input_batch, grammar_output):
    """A verify step whose requests are all greedy, with the vocabulary left split over the TP
    ranks. vLLM gathers the whole float32 logits of every verify row on every rank (an all-gather
    of rows x vocab x 4 bytes a step: 44 MB at Ergo's 48 requests) and its rejection sampler then
    reads only each row's largest logit and its token. Here a rank takes the best of its own
    columns (one op call), the ranks exchange the bests (16 bytes a row a rank), and vLLM's own
    rejection kernel verifies from them, the bests standing in for its per-block statistics; the
    bonus or rejected row's token is the same argmax.

    A rank that took this path while another did not would wait in a collective, so every decision
    reads only what the ranks have alike (the batch's sampling parameters and the runner's
    configuration) and a verdict they agree on: a row count's first call asks every rank's
    dispatcher, runs both the sharded verify and vLLM's own sample, and the ranks exchange whether
    the tokens agreed. Where any rank's did not, the row count stays vLLM's on every rank."""
    declined = _declined(self, input_batch, grammar_output)
    if declined is not None:
        return declined
    n_rows = int(input_batch.logits_indices.shape[0])
    verdicts = _VERDICTS.setdefault(self, {})
    if n_rows not in verdicts:
        if torch.cuda.is_current_stream_capturing():
            # the first call is checked against vLLM's, which a capture must not record
            _warn_once(
                self,
                n_rows,
                "not_warmed",
                "aklr Ergo greedy verify stays vLLM's at %d rows during capture: %s",
                n_rows,
                FallbackReason.NOT_WARMED.value,
            )
            return FallbackReason.NOT_WARMED
        declined, result, settled = _first_call(self, hidden_states, input_batch, grammar_output)
        if settled:
            verdicts[n_rows] = declined
            if declined is not None and _tp().rank_in_group == 0:
                # once a row count: the reason is the same on every rank
                _LOGGER.warning("aklr Ergo greedy verify stays vLLM's at %d rows: %s", n_rows, declined.value)
        # vLLM's sample ran last: its tokens stand
        return result
    declined = verdicts[n_rows]
    if declined is not None:
        return declined
    return _verify(self, hidden_states, input_batch)


@vllm_route(f"{_RUNNER}.add_requests", f"{_REQUESTS}.add_request", versions=(_ERGO_NIGHTLY,))
def _admit(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens):
    """vLLM's, keeping on the host the last token of the admitted request's prompt (the runner hands the
    tokens over as a list): whether Ergo's strict thinking can act on the request (``_add_request``)."""
    original(_admit)(self, req_id, prompt_len, all_token_ids, num_computed_tokens, max_tokens)
    slot = self.req_id_to_index[req_id]
    _PROMPT_ENDS.setdefault(self, {})[slot] = (req_id, int(all_token_ids[prompt_len - 1]))
    return None


@vllm_route(f"{_RUNNER}.add_requests", f"{_SAMPLER}.add_request", versions=(_ERGO_NIGHTLY,))
def _add_request(self, req_idx, sampling_params):
    """vLLM's, telling Ergo's strict thinking apart. vLLM serves Ergo's tokenizer with strict thinking on
    every request (``ErgoStrictThinkingLogitsProcessor``, which ``ErgoForCausalLMConfig`` adds), and the
    processor's ``add_request`` answers that it processes every request's logits, so the sampler marks every
    request as one whose logits it processes. The processor acts only on a request that reasons: one whose
    prompt ends with ``<ctrl1>``, until its first ``<ctrl2>``; it never changes another request's logits. So
    vLLM's add_request runs here with the other processors alone, what it marked is kept for ``_declined``
    (a request whose prompt ends with ``<ctrl1>`` counted as processed), and the processor's answer is then
    taken in as vLLM's add_request takes every processor's: the sampler's state is vLLM's."""
    strict = next((p for p in self.logits_processors if type(p).__name__ == _STRICT_THINKING), None)
    if strict is None:
        return FallbackReason.OUT_OF_CONTRACT
    processors = self.logits_processors
    self.logits_processors = [p for p in processors if p is not strict]
    try:
        original(_add_request)(self, req_idx, sampling_params)
    finally:
        self.logits_processors = processors
    req_id = self.req_states.index_to_req_id.get(req_idx)
    end = _PROMPT_ENDS.get(self.req_states, {}).get(req_idx)
    # a request the runner admitted past ``_admit`` (no end kept for it) counts as one that reasons
    reasons = end is None or end[0] != req_id or end[1] == strict.start_id
    processed = reasons or bool(self.needs_logits_processing[req_idx])
    _PROCESSED.setdefault(self, {})[req_idx] = (req_id, processed)
    may_mask = strict.add_request(req_idx, sampling_params)
    self.needs_logits_processing[req_idx] |= may_mask
    self.may_mask_logits[req_idx] |= may_mask
    return None


def _tp():
    from vllm.distributed import get_tp_group

    return get_tp_group()


def _processes(sampler, idx) -> bool:
    """Whether the sampler does anything to the logits of a request in slots ``idx``: its own mark, but for
    a request ``_add_request`` admitted, the mark with Ergo's strict thinking counted only where the request
    reasons. A slot whose request is not the one admitted there (an admission past the route) keeps the
    mark."""
    marked = idx[sampler.needs_logits_processing[idx]]
    if marked.size == 0:
        return False
    admitted, ids = _PROCESSED.get(sampler, {}), sampler.req_states.index_to_req_id
    return any(admitted.get(slot) != (ids.get(slot), False) for slot in marked.tolist())


def _declined(runner, input_batch, grammar_output) -> FallbackReason | None:
    """Why this step is vLLM's, from what every rank holds alike: a step without drafts, a request
    that is not greedy or whose logits vLLM processes or keeps (logprobs, penalties, masks, NaN
    counts, structured output, Ergo's strict thinking while the request reasons), a rejection method
    other than synthetic or exact acceptance, or a head whose ranks' columns side by side are not the
    vocabulary."""
    rejection, sampler, model = runner.rejection_sampler, runner.sampler, runner.model
    if (
        rejection is None
        or runner.speculator is None
        or input_batch.num_reqs == 0
        or input_batch.num_draft_tokens == 0
        or grammar_output is not None
        or runner.batch_sharder is not None
        or runner.masked_token_ids is not None
        or rejection.use_block_verification
        or rejection.fly_window_size
        or rejection.watermark_key is not None
        or rejection.enable_adaptive_verification
        or sampler.compute_nans
        or sampler.trace_replay_state is not None
        or sampler.return_sampling_mask
    ):
        return FallbackReason.OUT_OF_CONTRACT
    idx = input_batch.idx_mapping_np[: input_batch.num_reqs]
    if (
        np.any(sampler.sampling_states.temperature.np[idx] != 0.0)
        or _processes(sampler, idx)
        or sampler.get_logprobs_dims(idx) is not None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    head, world = getattr(model, "lm_head", None), _tp().world_size
    if (
        not hasattr(model, "compute_logits_local")
        or head is None
        or world < 2
        or head.tp_size != world
        # the ranks' columns side by side are the vocabulary, in order, with no padding between
        or head.org_vocab_size != head.num_embeddings_per_partition * world
    ):
        return FallbackReason.OUT_OF_CONTRACT
    return None


def _verify(runner, hidden_states, input_batch, local=None):
    """The sharded verify of an all-greedy step: what vLLM's sample returns."""
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

    tp, rejection, sampler = _tp(), runner.rejection_sampler, runner.sampler
    states, prefill_len = sampler.sampling_states, sampler.req_states.prefill_len.gpu
    markov = getattr(runner.speculator, "akr_sharded_markov", None)
    if hasattr(markov, "poll_health"):
        # Ergo's FP32 sharded Markov chain: its fail-stop, as the model state's sample logits polls it
        markov.poll_health()
    head = runner.model.lm_head
    if local is None:
        local = runner.model.compute_logits_local(hidden_states[input_batch.logits_indices])
    best = _served(ergo_verify_best(local, first_token=head.shard_indices.org_vocab_start_index))
    n_rows = local.shape[0]
    # each row's (best, never-winning) pairs of every rank, in vocabulary order
    candidates = _all_gather(tp, best.view(n_rows, 4)).view(n_rows, 2 * tp.world_size, 2)
    draft_sampled, pos = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        prefill_len,
    )
    sampled, num_sampled = greedy_verify(
        candidates,
        draft_sampled,
        pos,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        states.temperature.gpu,
        states.seeds.gpu,
        states.draft_temperature.gpu,
        rejection.synthetic_conditional_rates,
        rejection.num_speculative_steps,
    )
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping, prefill_len
    )
    output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
    )
    return output, num_sampled, num_rejected


@triton.jit
def _split_candidates(cand_ptr, s_row, s_block, s_pair, max_ptr, token_ptr, n_blocks, BLOCK: tl.constexpr):
    """A verify row's candidates [blocks, (score, token)] as the rejection kernel reads them: the scores
    float32 and contiguous, the tokens int64 (exact: a token id is an integer a float32 holds exactly)."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_blocks
    base = cand_ptr + row * s_row + cols * s_block
    tl.store(max_ptr + row * n_blocks + cols, tl.load(base, mask=mask), mask=mask)
    tl.store(token_ptr + row * n_blocks + cols, tl.load(base + s_pair, mask=mask).to(tl.int64), mask=mask)


@triton.jit
def _bonus(max_ptr, token_ptr, n_blocks, cu_ptr, sampled_ptr, s_sampled, num_ptr, BLOCK: tl.constexpr):
    """A request's token after its accepted drafts (torch's argmax of its row's block scores: the first
    largest, the first NaN where there is one), written at sampled[req, accepted]; the count past it."""
    req = tl.program_id(0)
    after = tl.load(num_ptr + req)
    row = tl.load(cu_ptr + req).to(tl.int64) + after
    cols = tl.arange(0, BLOCK)
    scores = tl.load(max_ptr + row * n_blocks + cols, mask=cols < n_blocks, other=float("-inf"))
    first_nan = tl.min(tl.where(scores != scores, cols, BLOCK), axis=0)
    best = tl.where(first_nan < n_blocks, first_nan, tl.argmax(scores, axis=0, tie_break_left=True))
    token = tl.load(token_ptr + row * n_blocks + best)
    tl.store(sampled_ptr + req.to(tl.int64) * s_sampled + after, token)
    tl.store(num_ptr + req, after + 1)


def greedy_verify(
    candidates,
    draft_sampled,
    pos,
    cu_num_logits,
    idx_mapping,
    temperature,
    seeds,
    draft_temperature,
    rates,
    num_steps,
):
    """rejection_sample's (sampled, num_sampled) for requests all at temperature 0, from the rows' candidates
    [rows, blocks, (score, token)] instead of their logits: vLLM's rejection kernel launched as rejection_sample
    launches it, the candidates standing in for its per-block statistics (a row's target argmax is the token of
    its first largest block); then the token after the accepted drafts, the bonus row's argmax or the rejected
    row's, which the kernel already wrote (vLLM's resampling at temperature 0). Around the rejection kernel, one
    launch splits the candidates into the scores and tokens it reads, and one writes that token and the count
    (torch's contiguous, long, argmax, gather, index, scatter_ and add, bit for bit; neither draws a random number)."""
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import _rejection_kernel

    num_reqs = cu_num_logits.shape[0] - 1
    n_rows, n_blocks = candidates.shape[0], candidates.shape[1]
    # the candidates' scores and tokens apart, as the rejection kernel reads them: one launch
    block_max = candidates.new_empty((n_rows, n_blocks))
    block_token = candidates.new_empty((n_rows, n_blocks), dtype=torch.int64)
    _split_candidates[(n_rows,)](
        candidates, candidates.stride(0), candidates.stride(1), candidates.stride(2), block_max, block_token,
        n_blocks, BLOCK=triton.next_power_of_2(n_blocks),
    )  # fmt: skip
    sampled = draft_sampled.new_empty((num_reqs, num_steps + 1), dtype=torch.int64)
    num_sampled = sampled.new_empty(num_reqs, dtype=torch.int32)
    rejected_logsumexp = block_max.new_empty((2, num_reqs))
    _rejection_kernel[(num_reqs,)](
        sampled,
        sampled.stride(0),
        num_sampled,
        rejected_logsumexp[0],
        rejected_logsumexp[1],
        # the target logits, which a greedy request reads only under a FLy window
        block_max,
        block_max.stride(0),
        block_token,
        block_token.stride(0),
        block_max,
        block_max.stride(0),
        block_max,
        block_max.stride(0),
        draft_sampled,
        None,
        0,
        0,
        0,
        None,
        block_max,
        block_max.stride(0),
        block_max,
        block_max.stride(0),
        cu_num_logits,
        idx_mapping,
        temperature,
        seeds,
        pos,
        rates,
        None,
        None,
        0,
        None,
        0.0,
        n_blocks,
        PADDED_VOCAB_NUM_BLOCKS=triton.next_power_of_2(n_blocks),
        HAS_DRAFT_LOGITS=False,
        SYNTHETIC_MODE=rates is not None,
        USE_BLOCK_VERIFICATION=False,
        FLY_WINDOW_SIZE=0,
        num_warps=1,
        draft_temp_ptr=draft_temperature,
    )
    # the token after the accepted drafts, written past them, and its count: one launch
    _bonus[(num_reqs,)](
        block_max, block_token, n_blocks, cu_num_logits, sampled, sampled.stride(0), num_sampled,
        BLOCK=triton.next_power_of_2(n_blocks),
    )  # fmt: skip
    return sampled, num_sampled


def _served(result):
    """An op's result once the ranks agreed to launch: the others are already in their collective."""
    if isinstance(result, FallbackReason):
        raise RuntimeError(f"aklr: a rank of Ergo's sharded greedy verify cannot fall back alone ({result})")
    return result


def _warn_once(runner, n_rows: int, tag: str, message: str, *args) -> None:
    if _tp().rank_in_group != 0:
        return
    seen = _WARNED.setdefault(runner, set())
    key = (n_rows, tag)
    if key not in seen:
        seen.add(key)
        _LOGGER.warning(message, *args)


def _is_finite(tensor: torch.Tensor) -> bool:
    return bool(torch.isfinite(tensor).all().item())


def _first_call(runner, hidden_states, input_batch, grammar_output):
    """(Why this row count stays vLLM's, or None where every rank's dispatcher serves the best and, having
    checked finite eager inputs/logits, run the sharded verify and then vLLM's own sample on the same step,
    agrees on the tokens; vLLM's result, which the step returns; whether the verdict is settled).

    Non-finite dummy warmup inputs or logits defer verification (``settled=False``) without launching
    ``ergo_verify_best`` or permanently declining ``n_rows``, so a subsequent finite eager call recovers.
    All-zero hidden states are allowed here (unlike linear-layer probes in ``draft_fc_shard.py``) because
    they remain finite and do not trigger NaN false-rejection in ``torch.equal``."""
    tp = _tp()
    head = runner.model.lm_head
    n_rows = int(input_batch.logits_indices.shape[0])
    shard = hidden_states.new_empty(
        (n_rows, head.num_embeddings_per_partition),
        dtype=runner.model.logits_processor.head_dtype or hidden_states.dtype,
    )
    reason = ergo_verify_best.fallback_reason(shard, first_token=head.shard_indices.org_vocab_start_index)
    declined = _first_reason(reason, tp.cpu_group)
    if declined is not None:
        result = original(_sample)(runner, hidden_states, input_batch, grammar_output)
        return declined, result, True

    selected = hidden_states[input_batch.logits_indices]
    if not _all_ranks(_is_finite(selected), tp.cpu_group):
        _warn_once(
            runner,
            n_rows,
            "nonfinite_hidden",
            "aklr Ergo greedy verify deferred at %d rows: eager hidden_states contain non-finite values on some TP rank",
            n_rows,
        )
        result = original(_sample)(runner, hidden_states, input_batch, grammar_output)
        return None, result, False

    local = runner.model.compute_logits_local(selected)
    if not _all_ranks(_is_finite(local), tp.cpu_group):
        _warn_once(
            runner,
            n_rows,
            "nonfinite_logits",
            "aklr Ergo greedy verify deferred at %d rows: eager local logits contain non-finite values on some TP rank",
            n_rows,
        )
        result = original(_sample)(runner, hidden_states, input_batch, grammar_output)
        return None, result, False

    ours, ours_sampled, _ = _verify(runner, hidden_states, input_batch, local=local)
    ours = (ours.sampled_token_ids, ours_sampled.clone())
    result = original(_sample)(runner, hidden_states, input_batch, grammar_output)
    if not _all_ranks(_agrees(ours, result), tp.cpu_group):
        return FallbackReason.INACCURATE, result, True
    if tp.rank_in_group == 0:
        # Mirror draft_fc_shard.py: confirm served status at WARNING level only after TP agreement passes.
        _LOGGER.warning(
            "aklr Ergo greedy verify served at %d rows: agrees with vLLM on every TP rank (finite eager check passed)",
            n_rows,
        )
    return None, result, True


def _agrees(ours, theirs) -> bool:
    """Whether the sharded verify's tokens are vLLM's: the counts, and each request's tokens up to its count."""
    (sampled, num_sampled), (output, their_num_sampled, _) = ours, theirs
    if not torch.equal(num_sampled, their_num_sampled):
        return False
    kept = torch.arange(sampled.shape[1], device=sampled.device)[None, :] < num_sampled[:, None]
    return bool(torch.equal(sampled[kept], output.sampled_token_ids[kept]))


def _all_gather(tp, shard):
    """The ranks' shards side by side along the last dim: aiter's all-gather where vLLM's TP
    communicator has it for the shard, else vLLM's."""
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
    """The lowest rank's reason among the ranks of ``cpu_group`` that declined, the same on every rank, or
    None where none did; every rank calls it at the same point."""
    reasons = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(reasons, None if declined is None else declined.value, group=cpu_group)
    return next((FallbackReason(reason) for reason in reasons if reason is not None), None)


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` passed ``ok``; every rank calls it at the same point."""
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)

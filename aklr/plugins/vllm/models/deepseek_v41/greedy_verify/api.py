# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The greedy verify tail's api and its vLLM routes.

vLLM 0.35.0 gathers every rank's logits columns on every rank, verifies each request's drafts on the whole
vocabulary (the rejection sampler's kernels), counts the drafted and verified drafts and updates the request state
(post_update), about twenty launches. A step whose requests are all greedy reads only each row's argmax there: the
op takes this rank's columns and does all of it, the ranks exchanging only their rows' bests. ``_sample`` serves
``GPUModelRunner.sample`` with it and keeps what it computed for the two calls of ``sample_tokens`` that follow:
``_get_num_drafted_and_verified`` returns the op's counts, ``_postprocess_sampled`` skips the post_update the op ran
(nothing between reads the request state on such a step: no prefill rows, so no prompt logprobs).

The op's ranks exchange their rows' bests inside its kernel, through peer memory the kernel's runtime maps over
vLLM's TP group (``runtime.setup``, at the first step every rank serves), so a rank that serves a step another does
not would wait there until its wait gives up, which faults the launch. Every decision reads only what is the same on
every rank: the runner's configuration and its LM head's split, agreed by the ranks at the first step that gets to
them, the step's batch (every rank schedules the same), and the dispatcher's verdict with the group's setup, agreed
at a key's first call. The TP group must be torch.distributed's default group, which the op's contract states.
``AKLR_DISABLE=deepseek_v41_greedy_verify@1.0`` hands every step to vLLM.

A served step's host work is the op's dispatch and launch and a few lookups: the verdicts stay with the runner, so a
later step of a key asks nothing again."""

from __future__ import annotations

import importlib
import logging
import weakref
from types import SimpleNamespace

import numpy as np
import torch.distributed as dist

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm import ranks
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.deepseek_v41.greedy_verify.contract import DEEPSEEK_V41_GREEDY_VERIFY

__all__ = ["deepseek_v41_greedy_verify"]

_LOGGER = logging.getLogger(__name__)
_SEEN: set[str] = set()
_RUNNER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner"
_CALLER = f"{_RUNNER}.sample_tokens"
# the three routes stand or fall together: the op runs post_update in place of postprocess_sampled's
_GROUP = "deepseek_v41_greedy_verify"
_WHAT = "DeepSeek-V4.1 greedy verify"
# a runner -> what the op reads of its LM head and rejection sampler, and the agreed verdicts by (device, requests,
# logits rows, synthetic): None where the op serves (the dispatcher's, with the kernel's group set up); else why its
# steps stay vLLM's
_RUNNERS: weakref.WeakKeyDictionary[object, SimpleNamespace | str] = weakref.WeakKeyDictionary()
# a runner -> its step the op served: (input batch, sampled, num_drafted, num_verified)
_SERVED: weakref.WeakKeyDictionary[object, SimpleNamespace] = weakref.WeakKeyDictionary()
_ASK = object()  # a key without a verdict yet


@api(DEEPSEEK_V41_GREEDY_VERIFY)
def deepseek_v41_greedy_verify(
    logits,
    idx_mapping,
    cu_num_logits,
    logits_indices,
    input_ids,
    positions,
    seq_lens,
    query_start_loc,
    prefill_len,
    seeds,
    draft_tokens,
    num_computed_tokens,  # written in place, as the next four
    last_sampled_tokens,
    output_bin_counts,
    all_token_ids,
    total_len,
    tp_size=4,
    rates=None,
    sampled=None,
    num_sampled=None,
    num_rejected=None,
    num_drafted=None,
    num_verified=None,
): ...


def _once(message: str, level: int = logging.INFO) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.log(level, "aklr %s %s", _WHAT, message)


def _head(model) -> tuple:
    """The LM head and logits processor of the model, or of the language model a multimodal one (DeepSeek-V4.1's
    checkpoints with a vision tower) hands compute_logits_local to; None where it has none."""
    model = getattr(model, "language_model", model)
    return getattr(model, "lm_head", None), getattr(model, "logits_processor", None)


def _runner_out_of_contract(runner, tp) -> str | None:
    """What of the runner no contract states, or None."""
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    rejection, sampler = runner.rejection_sampler, runner.sampler
    if type(rejection) is not RejectionSampler or type(sampler) is not Sampler:
        return "a custom or watermarking sampler"
    steps, rates = runner.req_states.draft_tokens.shape[1], rejection.synthetic_conditional_rates
    if (
        rejection.watermark_key is not None
        or rejection.fly_window_size
        or rejection.enable_adaptive_verification
        or runner.adaptive_verification is not None
        or rejection.num_speculative_steps != steps
        or (rates is not None and rates.shape != (steps,))
        or runner.model_state.num_new_sampled_tokens_per_step != 1
    ):
        return "a verification the op does not run (FLy, adaptive, watermarked, or other steps)"
    if sampler.compute_nans or sampler.return_sampling_mask or sampler.trace_replay_state is not None:
        return "a sampler that returns NaN counts or sampling masks, or replays traces"
    if (
        runner.batch_sharder is not None
        or runner.masked_token_ids is not None
        or runner.pcp_manager is not None
        or runner.pp_handler is not None
        or runner.aux_output_connector is not None
        or runner.lora_config
    ):
        return "batch-sharded sampling, masked tokens, PCP, PP, aux outputs or LoRA"
    model = runner.model
    head, processor = _head(model)
    if (
        not hasattr(model, "compute_logits_local")
        or head is None
        or processor is None
        or processor.scale != 1.0
        or processor.soft_cap is not None
        or processor.logits_as_input
        or processor.head_dtype not in (None, head.weight.dtype)
    ):
        return "an LM head whose logits are not its GEMM's"
    world, n_cols, vocab = tp.world_size, head.num_embeddings_per_partition, processor.org_vocab_size
    if (
        world < 2
        or world != dist.get_world_size()
        or tp.rank_in_group != dist.get_rank()
        or head.tp_size != world
        # rank r's columns are the vocabulary's from r * n_cols on, the last rank's at least one of them
        or head.shard_indices.org_vocab_start_index != tp.rank_in_group * n_cols
        or not n_cols * (world - 1) < vocab <= n_cols * world
        or head.org_vocab_size != vocab
        or sampler.penalties_state.output_bin_counts.shape[1] != vocab
    ):
        return "an LM head not split over the default group's ranks in order"
    return None


def _runner(runner) -> SimpleNamespace | str:
    """What the op reads of the runner, or why its steps stay vLLM's: the same on every rank, agreed at the first
    step that gets here, which every rank reaches at the same point."""
    known = _RUNNERS.get(runner)
    if known is None:
        from vllm.distributed import get_tp_group
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

        tp = get_tp_group()
        why = _runner_out_of_contract(runner, tp)
        if not ranks.all_ranks(why is None, tp.cpu_group):
            why = why or "another TP rank's runner"
        head, processor = _head(runner.model)
        known = _RUNNERS[runner] = why or SimpleNamespace(
            cpu_group=tp.cpu_group,
            n_cols=head.num_embeddings_per_partition,
            # the rows of one verify chunk of vLLM's rejection sampler
            max_rows=get_max_chunk_logits(processor.org_vocab_size),
            scalars={"tp_size": tp.world_size, "rates": runner.rejection_sampler.synthetic_conditional_rates},
            # the dispatcher's agreed verdicts with their kernels' packages, the verdicts that stand, and the kernels'
            # groups by (device, package), None where the ranks agreed one cannot be set up
            agreed={},
            verdicts={},
            groups={},
            output=SamplerOutput,
        )
    return known


def _step_out_of_contract(runner, input_batch, grammar_output, max_rows: int) -> str | None:
    """What of the step no contract states, or None: every rank's scheduler state, alike."""
    if (
        input_batch.num_reqs == 0
        or input_batch.num_draft_tokens == 0
        or input_batch.num_draft_tokens_per_req is None
        or runner.speculator is None
    ):
        return "a step without drafts"
    if grammar_output is not None:
        return "a step with structured output"
    if input_batch.has_prefill:
        return "a step with prefill rows"
    sampler, idx = runner.sampler, input_batch.idx_mapping_np
    if np.any(sampler.sampling_states.temperature.np[idx] != 0):
        return "a step with requests sampled at a temperature"
    if np.any(sampler.needs_logits_processing[idx]) or sampler.get_logprobs_dims(idx) is not None:
        return "a step with processed logits or logprobs"
    if input_batch.logits_indices.shape[0] > max_rows:
        return "a step of more rows than one verify chunk"
    return None


def _verdict(runner: SimpleNamespace, key: tuple, logits, step: tuple, state: tuple) -> FallbackReason | None:
    """The verdict on a key's steps, the same on every rank: the dispatcher's, asked before the head runs of
    ``logits``, a stand-in of the logits' shape and dtype, then where it serves the kernel's group, set up over
    vLLM's TP group by the first key served. Kept but for NOT_WARMED (a Point warms at its first eager call)."""
    verdict, package = ranks.agreed(
        deepseek_v41_greedy_verify,
        (logits, *step, *state),
        runner.scalars,
        key,
        runner.cpu_group,
        runner.agreed,
    )
    if verdict is None and not _group(runner.groups, key[0], package):
        verdict = FallbackReason.OUT_OF_CONTRACT
    if verdict is not FallbackReason.NOT_WARMED:
        runner.verdicts[key] = verdict
    return verdict


def _group(groups: dict, device, package: str) -> bool:
    """Whether the group of the kernel in ``package`` is set up on ``device``: by its runtime over vLLM's TP group, at
    the first call that gets here, every rank's (the runtime keeps a device's group for a later runner). No step
    watches it: a rank whose wait in the kernel gives up faults its launch, which ends its worker, and the other
    ranks' waits on it give up as well."""
    key = (device, package)
    if key not in groups:
        from vllm.distributed import get_tp_group

        runtime = importlib.import_module(f"{package}.runtime")
        tp = get_tp_group()
        groups[key] = runtime.setup(tp.cpu_group, tp.rank_in_group, tp.world_size, device)
        if groups[key] is None:
            _once("falls back: the kernel's peer memory could not be set up", logging.WARNING)
    return groups[key] is not None


@vllm_route(_CALLER, f"{_RUNNER}.sample", versions=("0.35.0",), group=_GROUP)
def _sample(self, hidden_states, input_batch, grammar_output):
    """A step of greedy requests' drafts verified by the op on this rank's logits columns: (vLLM's SamplerOutput, its
    num_sampled, its num_rejected), the request state updated as post_update does."""
    _SERVED.pop(self, None)
    if self.rejection_sampler is None:
        return FallbackReason.OUT_OF_CONTRACT
    runner = _runner(self)
    why = runner if isinstance(runner, str) else None
    why = why or _step_out_of_contract(self, input_batch, grammar_output, runner.max_rows)
    if why is not None:
        _once(f"falls back: {why}")
        return FallbackReason.OUT_OF_CONTRACT
    req_states, sampler, rows = self.req_states, self.sampler, input_batch.logits_indices.shape[0]
    step = ranks.aligned(
        input_batch.idx_mapping,
        input_batch.cu_num_logits,
        input_batch.logits_indices,
        input_batch.input_ids,
        input_batch.positions,
        input_batch.seq_lens,
        input_batch.query_start_loc,
    )
    state = (
        req_states.prefill_len.gpu,
        sampler.sampling_states.seeds.gpu,
        req_states.draft_tokens,
        req_states.num_computed_tokens.gpu,
        req_states.last_sampled_tokens,
        sampler.penalties_state.output_bin_counts,
        req_states.all_token_ids.gpu,
        req_states.total_len.gpu,
    )
    key = (hidden_states.device, input_batch.num_reqs, rows, runner.scalars["rates"] is not None)
    verdict = runner.verdicts.get(key, _ASK)
    if verdict is _ASK:
        verdict = _verdict(runner, key, hidden_states.new_empty((rows, runner.n_cols)), step, state)
    if verdict is not None:
        _once(f"falls back at {input_batch.num_reqs} requests, {rows} rows: {verdict.value}")
        return verdict
    if rows == input_batch.num_tokens:
        # every token of the step a logits row: the logits indices are the tokens in order
        hidden = hidden_states[:rows]
    else:
        hidden = hidden_states[input_batch.logits_indices]
    logits = self.model.compute_logits_local(hidden)
    sampled, num_sampled, num_rejected, num_drafted, num_verified = ranks.served(
        deepseek_v41_greedy_verify,
        (logits, *step, *state),
        runner.scalars,
        _WHAT,
        DEEPSEEK_V41_GREEDY_VERIFY.contract_id,
    )
    _SERVED[self] = SimpleNamespace(
        input_batch=input_batch, sampled=sampled, num_drafted=num_drafted, num_verified=num_verified
    )
    # a warning, so that the line shows at any vLLM log level: once, at the first step served
    _once("serves greedy DSpark steps", logging.WARNING)
    out = runner.output(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
    return out, num_sampled, num_rejected


@vllm_route(_CALLER, f"{_RUNNER}._get_num_drafted_and_verified", versions=("0.35.0",), group=_GROUP)
def _get_num_drafted_and_verified(self, input_batch):
    """The op's counts of the step it served."""
    served = _SERVED.get(self)
    if served is None or served.input_batch is not input_batch:
        return FallbackReason.OUT_OF_CONTRACT
    return served.num_drafted, served.num_verified


@vllm_route(_CALLER, f"{_RUNNER}.postprocess_sampled", versions=("0.35.0",), group=_GROUP)
def _postprocess_sampled(
    self, idx_mapping, sampled_tokens, num_sampled, num_rejected, query_start_loc=None, draft_tokens=None
):
    """The model state's postprocessing of the step the op served, whose post_update the op ran."""
    served = _SERVED.pop(self, None)
    if served is None or served.sampled is not sampled_tokens:
        return FallbackReason.OUT_OF_CONTRACT
    self.model_state.postprocess_state(idx_mapping, num_sampled, self.req_states.num_computed_tokens.gpu)
    return None

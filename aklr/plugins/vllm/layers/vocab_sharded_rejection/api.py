# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The target's sampling step on vLLM 0.35 (``GPUModelRunner.sample``, ``v1/worker/gpu/model_runner.py``) with its
speculative verification as ``vocab_sharded_rejection_sample`` where the op serves: the lm_head's columns stay on
their rank (``LogitsProcessor(lm_head, h, skip_gather=True)``, the GEMM vLLM runs before its all-gather), and the op
verifies on them, exchanging a few columns and the blocks' results instead of every rank's logits.

It takes the step where vLLM's own path is the plain verification: no batch sharding of its own, no masked tokens, no
grammar; draft tokens and a rejection sampler with draft logits (a replicated cache) and synthetic or probability-ratio
acceptance (no block verification, no FLy window, no watermark, no adaptive verification); a sampler that computes no
NaN counts, no logprobs, no sampling mask, fp32 noise, no trace replay, and no request of the batch with logits
processing (penalties, temperature, top-k / top-p: vLLM's own then changes the logits before verifying) or a masked
vocabulary; n_spec + 1 rows a request, one chunk; an lm_head with no soft cap, no scale, no head dtype of its own and
no vocabulary padding. Elsewhere vLLM's ``sample`` runs as it is, nothing launched before. The op's dispatch decides
from the call's shapes, the same on every rank, before anything launches; a call it then declines runs vLLM's own
verification on the shards all-gathered, as ``_gather_logits`` would have made them.

The route repeats ``sample``'s 30 lines of vLLM 0.35.0's code for that path; a release that changes them needs it
changed with them (it is declared for 0.35.0 alone)."""

from __future__ import annotations

import importlib
import logging

import numpy as np
import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.layers.vocab_sharded_rejection.contract import VOCAB_SHARDED_REJECTION_SAMPLE

__all__ = ["vocab_sharded_rejection_sample"]

_LOGGER = logging.getLogger(__name__)
_VERSIONS = ("0.35.0",)
_CALLER = "vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample_tokens"
_SAMPLE = "vllm.v1.worker.gpu.model_runner.GPUModelRunner.sample"


@api(VOCAB_SHARDED_REJECTION_SAMPLE)
def vocab_sharded_rejection_sample(
    logits_local,
    draft_logits,
    draft_sampled,
    pos,
    idx_mapping,
    temperature,
    seeds,
    synthetic_rates,
    tp_size=4,
    synthetic=1,
    sampled=None,
    num_sampled=None,
): ...


def _head(model):
    """The model's lm_head and logits processor (a multimodal wrapper's language model's)."""
    lm = getattr(model, "language_model", model)
    return getattr(lm, "lm_head", None), getattr(lm, "logits_processor", None)


def _declined(runner, hidden_states, input_batch, grammar_output) -> str | None:
    """Why the op does not take this step (vLLM's own ``sample`` runs then), decided before anything launches."""
    rs, spec = runner.rejection_sampler, runner.speculator
    if runner.batch_sharder is not None or runner.masked_token_ids is not None or grammar_output is not None:
        return "vLLM's own batch sharding, a masked vocabulary or a grammar"
    if input_batch.num_reqs == 0 or input_batch.num_draft_tokens == 0 or rs is None or spec is None:
        return "no draft tokens to verify"
    if rs.use_block_verification or rs.fly_window_size > 0 or rs.watermark_key is not None:
        return "block verification, a FLy window or a watermark"
    if rs.enable_adaptive_verification:
        return "adaptive verification"
    sampler, reqs = rs.sampler, input_batch.idx_mapping_np
    if sampler.compute_nans or sampler.return_sampling_mask or sampler.use_fp64_gumbel:
        return "NaN counts, a sampling mask or fp64 noise"
    if sampler.trace_replay_state is not None or sampler.get_logprobs_dims(reqs) is not None:
        return "a trace replay or logprobs"
    if np.any(sampler.needs_logits_processing[reqs]) or np.any(sampler.may_mask_logits[reqs]):
        return "a request with logits processing or a masked vocabulary"
    draft = spec.draft_logits
    if draft is None or draft.row_mapping is not None:
        return "no draft logits, or a cache sharded by rows"
    k = rs.num_speculative_steps
    n_reqs, rows = input_batch.num_reqs, int(input_batch.logits_indices.shape[0])
    if rows != n_reqs * (k + 1) or not np.array_equal(
        input_batch.cu_num_logits_np[: n_reqs + 1], np.arange(n_reqs + 1) * (k + 1)
    ):
        return "a request with other than n_spec + 1 rows"
    lm_head, processor = _head(runner.model)
    if lm_head is None or processor is None or processor.logits_as_input:
        return "no lm_head and logits processor"
    if processor.soft_cap is not None or processor.scale != 1.0:
        return "a soft cap or a scale on the logits"
    if processor.head_dtype is not None and processor.head_dtype != hidden_states.dtype:
        return "an lm_head dtype of its own"
    if lm_head.tp_size < 2 or lm_head.shard_indices.num_org_vocab_padding > 0:
        return "no vocabulary shards, or a padded vocabulary"
    if processor.org_vocab_size != lm_head.tp_size * lm_head.weight.shape[0]:
        return "a vocabulary other than the shards side by side"
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

    if rows > get_max_chunk_logits(processor.org_vocab_size):
        return "more rows than vLLM verifies in one chunk"
    return None


def _setup(op_serving, device) -> None:
    """The kernel's group on ``device``: vLLM's tensor-parallel device group (no collective: the group is vLLM's)."""
    from vllm.distributed import get_tp_group

    runtime = importlib.import_module(op_serving.misc["module_name"].rpartition(".")[0] + ".runtime")
    if device not in runtime.GROUPS:
        runtime.setup(device, get_tp_group().device_group)


@vllm_route(_CALLER, _SAMPLE, versions=_VERSIONS)
def _sample(self, hidden_states, input_batch, grammar_output):
    """vLLM's ``sample`` for the plain verification step with the op verifying on the vocabulary shards; else
    vLLM's own."""
    why = _declined(self, hidden_states, input_batch, grammar_output)
    if why is not None:
        return FallbackReason.OUT_OF_CONTRACT
    from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

    rs = self.rejection_sampler
    lm_head, processor = _head(self.model)
    k = rs.num_speculative_steps
    n_reqs = input_batch.num_reqs
    tp, shard = lm_head.tp_size, lm_head.weight.shape[0]
    device = hidden_states.device
    synthetic = rs.synthetic_conditional_rates is not None
    rates = (
        rs.synthetic_conditional_rates if synthetic else torch.zeros(k, dtype=torch.float32, device=device)
    )
    states = rs.sampler.sampling_states
    draft = self.speculator.draft_logits.values
    sampled = torch.empty(n_reqs, k + 1, dtype=torch.int64, device=device)
    num_sampled = torch.empty(n_reqs, dtype=torch.int32, device=device)
    # the op's dispatch on the call's shapes (the same on every rank), before anything launches
    probe = torch.empty(n_reqs, k + 1, shard, dtype=hidden_states.dtype, device=device)
    args = dict(
        draft_logits=draft,
        draft_sampled=input_batch.input_ids[input_batch.logits_indices].view(n_reqs, k + 1),
        pos=input_batch.positions[input_batch.logits_indices].view(n_reqs, k + 1),
        idx_mapping=input_batch.idx_mapping,
        temperature=states.temperature.gpu,
        seeds=states.seeds.gpu,
        synthetic_rates=rates,
        tp_size=tp,
        synthetic=int(synthetic),
        sampled=sampled,
        num_sampled=num_sampled,
    )
    serving = vocab_sharded_rejection_sample.serving(probe, **args)
    if isinstance(serving, FallbackReason):
        return serving
    _setup(serving, device)

    sample_hidden_states = hidden_states[input_batch.logits_indices]
    logits_local = processor(lm_head, sample_hidden_states, skip_gather=True)
    draft_sampled, pos = gather_draft_sampled(
        input_batch.input_ids,
        input_batch.positions,
        input_batch.logits_indices,
        input_batch.expanded_idx_mapping,
        input_batch.expanded_local_pos,
        rs.sampler.req_states.prefill_len.gpu,
    )
    args.update(draft_sampled=draft_sampled.view(n_reqs, k + 1), pos=pos.view(n_reqs, k + 1))
    served = vocab_sharded_rejection_sample(logits_local.view(n_reqs, k + 1, shard), **args)
    if isinstance(served, FallbackReason):
        # declined past its dispatch (a bug): vLLM's verification on the shards all-gathered, as _gather_logits does
        _LOGGER.warning("vocab_sharded_rejection_sample declined a call its dispatch took: %s", served)
        from vllm.distributed import tensor_model_parallel_all_gather

        logits = tensor_model_parallel_all_gather(logits_local)[..., : processor.org_vocab_size]
        sampler_output = rs(logits, input_batch, self.speculator.draft_logits)
        return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected
    num_sampled, num_rejected = get_num_sampled_and_rejected(
        num_sampled,
        input_batch.seq_lens,
        input_batch.cu_num_logits,
        input_batch.idx_mapping,
        rs.sampler.req_states.prefill_len.gpu,
    )
    sampler_output = SamplerOutput(
        sampled_token_ids=sampled,
        logprobs_tensors=None,
        num_nans=None,
        num_sampled=num_sampled,
        num_rejected=num_rejected,
        sampling_mask_tensors=None,
    )
    return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs on ROCm for the same work, with its own functions.

A round: ``DSparkSpeculator._sample_markov_chain`` itself, cut to one round on the call's
columns, on a speculator and a draft model that hold only what the method reads: vLLM's
embedding lookup, its unquantized GEMM for the bias (``rocm_unquantized_gemm``, as the Markov
head's ``ParallelLMHead`` applies it), the bf16 add, ``MuseSparkDSparkForCausalLM``'s output
transform, the scatter into the draft-to-target buffer and ``gumbel_sample``. vLLM samples a round's token from the whole vocabulary on every
rank and so needs no candidates: after the first round the baseline reads a token off the first
candidate, the least it can do to have one.

The finish: vLLM keeps a round's logits inside its sampler's kernel, which a round's baseline
already runs; what is left of its work is the output transform of every round's biased logits
and their rows in the cache, here vLLM's transform and torch's indexed store."""

import functools
from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MuseSparkDraftMarkovFinishBaseline", "MuseSparkDraftMarkovRoundBaseline"]


@functools.cache
def _step_cols(n_rounds, device):
    """DSparkSpeculator._step_cols: the round indices, built once."""
    return torch.arange(n_rounds, dtype=torch.int32, device=device)


@functools.cache
def _no_hidden(rows, device):
    """The backbone's rows of the sampled positions, which the loop slices and a head without a
    recurrent state never reads."""
    return torch.zeros((rows, 1), dtype=torch.bfloat16, device=device)


@functools.cache
def _columns(n_cols, device):
    """DSparkSpeculator._d2t_scatter_index of a draft whose tokens are the target's."""
    return torch.arange(n_cols, device=device)


@functools.cache
def _scatter_buffer(n_reqs, n_cols, dtype, device):
    """DSparkSpeculator._draft_scatter_buf: allocated once, overwritten by every round."""
    return torch.full((n_reqs, n_cols), float("-inf"), dtype=dtype, device=device)


class _Draft:
    """The methods of vLLM's draft model the rounds call, on the Markov head's two weights."""

    def __init__(self, embed_weight, proj_weight, multiplier, soft_cap):
        self.embed_weight, self.proj_weight = embed_weight, proj_weight
        self.output_multiplier, self.output_soft_cap_temp = multiplier, soft_cap

    def markov_embed(self, token_ids):
        """DSparkMarkovHead.embed: nn.Embedding's lookup."""
        return torch.nn.functional.embedding(token_ids, self.embed_weight)

    def markov_bias(self, markov_embed):
        """DSparkMarkovHead.bias: LogitsProcessor on a ParallelLMHead without TP, bias or scale."""
        from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

        return dispatch_unquantized_gemm()(None, markov_embed, self.proj_weight, None)

    def apply_output_logit_transform(self, logits):
        try:  # vLLM 0.35.0 moved the draft to amd/dspark.py; the transform is the same
            from vllm.models.muse_spark.amd.dspark import MuseSparkDSparkForCausalLM
        except ImportError:
            from vllm.models.muse_spark.common.dspark import MuseSparkDSparkForCausalLM

        return MuseSparkDSparkForCausalLM.apply_output_logit_transform(self, logits)


class MuseSparkDraftMarkovRoundBaseline(OpBaseline):
    def baseline(
        self,
        *,
        logits,
        embed_weight,
        proj_weight,
        slots,
        positions,
        temperature,
        seeds,
        biased,
        picked,
        prev,
        multiplier=0.17677669227123260498046875,
        soft_cap=20.0,
        round_idx=1,
        first_token=25256,
        candidates=None,
        best=None,
    ):
        """vLLM's loop for this round on these columns. It samples one token of them a request,
        from noise keyed by the column, and keeps neither the biased logits nor the spans' bests."""
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

        n_reqs, n_rounds, _ = logits.shape
        speculator = SimpleNamespace(
            num_speculative_steps=1,
            model=_Draft(embed_weight, proj_weight, multiplier, soft_cap),
            use_confidence_head=False,
            acceptance_estimator=None,
            draft_watermarker=None,
            # the rounds' baseline keeps no logits: the finish's stores them
            draft_logits=SimpleNamespace(values=None, row_mapping=None),
            temperature=temperature,
            seeds=seeds,
            use_fp64_gumbel=False,
            _fuse_markov_bias=False,
            # the released draft's map of every token to itself: vLLM scatters the round's transformed
            # logits into a buffer of the cache's dtype and samples from that
            _d2t_scatter_index=_columns(logits.shape[-1], logits.device),
            _draft_scatter_buf=_scatter_buffer(n_reqs, logits.shape[-1], logits.dtype, logits.device),
            _step_cols=_step_cols(n_rounds, logits.device)[round_idx : round_idx + 1],
        )
        for method in ("_markov_step", "_sample_logits", "_maybe_predict_acceptance"):
            setattr(speculator, method, getattr(DSparkSpeculator, method).__get__(speculator))
        if candidates is not None:
            prev = candidates[:, 0, 1].abs().long()
        # vLLM writes the tokens into the speculator's own buffer
        sampled = torch.empty((n_reqs, 1), dtype=torch.int64, device=logits.device)
        DSparkSpeculator._sample_markov_chain(
            speculator,
            logits[:, round_idx : round_idx + 1],
            _no_hidden(n_reqs, logits.device),
            prev,
            slots[:, None],
            positions[:, round_idx : round_idx + 1],
            sampled,
        )
        return {}


class MuseSparkDraftMarkovFinishBaseline(OpBaseline):
    def baseline(
        self,
        *,
        biased,
        slots,
        candidates,
        cache,
        picked,
        multiplier=0.17677669227123260498046875,
        soft_cap=20.0,
        out=None,
    ):
        """vLLM's output transform of each round's biased logits (as its loop applies it, a round
        at a time), rounded into the cache's rows as its sampling kernel's store rounds it, and
        the last token off the first candidate. A request without a slot writes the cache's last
        row here, where vLLM's kernel writes none: the same bytes move."""
        draft = _Draft(None, None, multiplier, soft_cap)
        for round_idx in range(biased.shape[1]):
            cache[slots, round_idx] = draft.apply_output_logit_transform(biased[:, round_idx]).to(cache.dtype)
        tokens = picked.clone()
        tokens[:, -1] = candidates[:, 0, 1].abs().long()
        return {"out": tokens}

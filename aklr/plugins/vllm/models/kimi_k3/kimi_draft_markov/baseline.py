# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.35.0 runs on ROCm for the same work, with its own functions.

A round: ``DSparkSpeculator._sample_markov_chain`` itself, cut to one round on the call's columns, on a speculator
and a draft model that hold only what the method reads: vLLM's embedding lookup, its unquantized GEMM for the bias
(``rocm_unquantized_gemm``, as the Markov head's ``ParallelLMHead`` applies it) and ``gumbel_sample``, which adds
the bias to the base logits itself (the fused path of a draft with no output transform and no draft-to-target map).
vLLM samples a round's token from the whole vocabulary on every rank and so needs no candidates: every round of the
baseline starts from ``prev``. vLLM's loop holds its previous token and any valid one costs the same, so the baseline
launches nothing to find one.

The finish: vLLM writes a round's logits into the cache inside its sampler's launch (the rounds' baseline runs that
launch with no cache to write). Here the rows of every round are one indexed store of their own, a launch vLLM does
not have, so the finish's speedup over this baseline is not by itself a speedup over vLLM's path."""

import functools
from types import SimpleNamespace

import torch
from torch.utils.weak import WeakTensorKeyDictionary

from aklr.core.contract.baseline import OpBaseline

__all__ = ["KimiK3DraftMarkovFinishBaseline", "KimiK3DraftMarkovRoundBaseline"]


@functools.cache
def _step_cols(n_rounds, device):
    """DSparkSpeculator._step_cols: the round indices, built once."""
    return torch.arange(n_rounds, dtype=torch.int32, device=device)


@functools.cache
def _no_hidden(rows, device):
    """The backbone's rows of the sampled positions, which the loop slices and a head without a recurrent state
    never reads."""
    return torch.zeros((rows, 1), dtype=torch.bfloat16, device=device)


def _token_of(candidates, vocab):
    """Each request's token of its first largest score, cut to an integer in [0, vocab - 1]."""
    first = candidates[..., 0].argmax(dim=1, keepdim=True)
    return candidates[..., 1].gather(1, first)[:, 0].clamp(0, vocab - 1).long()


# the requests with a slot, by the slots tensor: read at its first call, an eager one, so a graph's calls hold them
_WITH_SLOT = WeakTensorKeyDictionary()


def _with_slot(slots):
    rows = _WITH_SLOT.get(slots)
    if rows is None:
        rows = _WITH_SLOT[slots] = (slots >= 0).nonzero()[:, 0]
    return rows


class _Draft:
    """The methods of vLLM's draft model the rounds call, on the Markov head's two weights."""

    def __init__(self, embed_weight, proj_weight):
        self.embed_weight, self.proj_weight = embed_weight, proj_weight

    def markov_embed(self, token_ids):
        """DSparkMarkovHead.embed: nn.Embedding's lookup."""
        return torch.nn.functional.embedding(token_ids, self.embed_weight)

    def markov_bias(self, markov_embed):
        """DSparkMarkovHead.bias: LogitsProcessor on a ParallelLMHead without TP, bias or scale."""
        from vllm.model_executor.layers.utils import dispatch_unquantized_gemm

        return dispatch_unquantized_gemm()(None, markov_embed, self.proj_weight, None)


class KimiK3DraftMarkovRoundBaseline(OpBaseline):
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
        round_idx=1,
        first_token=0,
        candidates=None,
        best=None,
    ):
        """vLLM's loop for this round on these columns. It samples one token of them a request, from noise keyed by
        the column, and keeps neither the biased logits nor the spans' bests."""
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

        n_reqs, n_rounds, _ = logits.shape
        speculator = SimpleNamespace(
            num_speculative_steps=1,
            model=_Draft(embed_weight, proj_weight),
            use_confidence_head=False,
            acceptance_estimator=None,
            draft_watermarker=None,
            # the rounds' baseline keeps no logits: the finish's stores them
            draft_logits=SimpleNamespace(values=None, row_mapping=None),
            temperature=temperature,
            seeds=seeds,
            use_fp64_gumbel=False,
            _fuse_markov_bias=True,
            _d2t_scatter_index=None,
            _step_cols=_step_cols(n_rounds, logits.device)[round_idx : round_idx + 1],
        )
        for method in ("_markov_step", "_sample_logits", "_maybe_predict_acceptance"):
            setattr(speculator, method, getattr(DSparkSpeculator, method).__get__(speculator))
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


class KimiK3DraftMarkovFinishBaseline(OpBaseline):
    def baseline(self, *, biased, slots, candidates, cache, picked, out=None):
        """Every round's biased logits of each request with a slot into the cache, in one indexed store (a request
        without one writes nothing, as in vLLM's sampler), and the last token off the candidates."""
        tokens = picked.clone()
        tokens[:, -1] = _token_of(candidates, biased.shape[-1])
        rows = _with_slot(slots)
        if len(rows) < len(slots):
            biased, slots = biased.index_select(0, rows), slots.index_select(0, rows)
        cache.index_copy_(0, slots, biased.to(cache.dtype))
        return {"out": tokens}

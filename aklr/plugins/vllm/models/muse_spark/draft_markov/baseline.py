# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What vLLM 0.34.0 runs on ROCm: ``DSparkSpeculator._sample_markov_chain`` itself, on a
speculator and a draft model that hold only what the method reads. A round is vLLM's embedding
lookup, its unquantized GEMM for the bias (``rocm_unquantized_gemm``, as the Markov head's
``ParallelLMHead`` applies it), the bf16 add, ``MuseSparkDSparkForCausalLM``'s output transform
and ``gumbel_sample`` with the draft-logits cache."""

import functools
from types import SimpleNamespace

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["MuseSparkDraftMarkovBaseline"]


@functools.cache
def _step_cols(n_rounds, device):
    """DSparkSpeculator._step_cols: the round indices, built once."""
    return torch.arange(n_rounds, dtype=torch.int32, device=device)


@functools.cache
def _no_hidden(rows, device):
    """The backbone's rows of the sampled positions, which the loop slices and a head without a
    recurrent state never reads."""
    return torch.zeros((rows, 1), dtype=torch.bfloat16, device=device)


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
        from vllm.models.muse_spark.common.dspark import MuseSparkDSparkForCausalLM

        return MuseSparkDSparkForCausalLM.apply_output_logit_transform(self, logits)


class MuseSparkDraftMarkovBaseline(OpBaseline):
    def baseline(
        self,
        *,
        logits,
        embed_weight,
        proj_weight,
        prev,
        slots,
        positions,
        temperature,
        seeds,
        cache,
        multiplier=0.17677669227123260498046875,
        soft_cap=20.0,
        out=None,
    ):
        """vLLM's loop; it writes ``cache`` for the requests with a slot."""
        from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

        n_reqs, n_rounds, _ = logits.shape
        speculator = SimpleNamespace(
            num_speculative_steps=n_rounds,
            model=_Draft(embed_weight, proj_weight, multiplier, soft_cap),
            use_confidence_head=False,
            acceptance_estimator=None,
            draft_watermarker=None,
            draft_logits=SimpleNamespace(values=cache, row_mapping=None),
            temperature=temperature,
            seeds=seeds,
            use_fp64_gumbel=False,
            _fuse_markov_bias=False,
            _d2t_scatter_index=None,
            _step_cols=_step_cols(n_rounds, logits.device),
        )
        for method in ("_markov_step", "_sample_logits", "_maybe_predict_acceptance"):
            setattr(speculator, method, getattr(DSparkSpeculator, method).__get__(speculator))
        # vLLM writes the tokens into the speculator's own buffer
        tokens = torch.empty((n_reqs, n_rounds), dtype=torch.int64, device=logits.device)
        DSparkSpeculator._sample_markov_chain(
            speculator,
            logits,
            _no_hidden(n_reqs * n_rounds, logits.device),
            prev,
            # a request's rounds share its slot (sample_idx_mapping)
            slots[:, None].expand(n_reqs, n_rounds),
            positions,
            tokens,
        )
        return {"out": tokens}

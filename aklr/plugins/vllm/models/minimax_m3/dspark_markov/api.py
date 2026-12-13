# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSpark draft's sequential Markov sampling on vLLM 0.35 (``DSparkSpeculator._sample_markov_chain``,
``v1/worker/gpu/spec_decode/dspark/speculator.py``), each position past its bias GEMM as
``minimax_m3_dspark_markov_step`` where the op serves.

vLLM runs seven launches a position: the Markov embedding of the previous token, the bias GEMM, ``sample_pos - 1``,
the request-state column made contiguous, the Gumbel kernel, the combine kernel and the copy into ``out_tokens``. The
route keeps vLLM's own anchor gather and first embedding, and vLLM's own bias GEMM at every position (``markov_bias``:
AKLR's gemm@1.0 serves it, at the bandwidth floor); the op takes the rest of a position and the next position's
embedding (its kernel: two launches, no atomics): three launches a position. A position the op does not take at a
call runs vLLM's own statements for it, so the chain is the same either way.

It takes the call where vLLM's loop is the plain one: a model with no fused chain of its own
(``sample_markov_chain``), no recurrent Markov head, no confidence head; the bias fused into the Gumbel kernel
(``_fuse_markov_bias``: a draft logits cache, no reduced vocabulary, no watermarker, no acceptance estimator, no
output transform); fp32 Gumbel noise; a replicated cache; the anchor gather of ``_sample_sequential`` (the sharded
loop hands no ``prev_indices``). Elsewhere vLLM's own loop runs, nothing launched before.

The route sits on ``_sample_markov_chain``: Muse Spark's route holds its caller ``_sample_sequential`` and declines
MiniMax's draft, whose fallback then calls this. Cost of the placement: the route repeats the loop's 20 lines of
vLLM 0.35.0's code; a release that changes them needs it changed with them (it is declared for 0.35.0 alone)."""

from __future__ import annotations

import logging

import torch

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.minimax_m3.dspark_markov.contract import MINIMAX_M3_DSPARK_MARKOV_STEP

# and the route (``hook.routes()`` registers it on import)
__all__ = ["minimax_m3_dspark_markov_step"]

_LOGGER = logging.getLogger(__name__)


@api(MINIMAX_M3_DSPARK_MARKOV_STEP)
def minimax_m3_dspark_markov_step(
    base_logits,
    bias,
    idx_map,
    sample_pos,
    temperature,
    seeds,
    markov_w1,
    draft_logits,
    out_tokens,
    step=0,
    embed=None,
): ...


def _declined(spec, base_logits, prev_indices) -> str | None:
    """Why the op does not take this chain (vLLM's own loop runs then), decided before anything launches."""
    model = spec.model
    if prev_indices is None:
        return "no anchor gather: the sharded loop"
    if getattr(model, "sample_markov_chain", None) is not None:
        return "the draft fuses its own chain"
    if getattr(model, "has_recurrent_markov_head", False) or spec.use_confidence_head:
        return "a recurrent Markov head or a confidence head"
    if not spec._fuse_markov_bias or spec.use_fp64_gumbel:
        return "the bias not fused into the Gumbel kernel, or fp64 noise"
    cache = spec.draft_logits
    if cache.row_mapping is not None:
        return "a batch-sharded draft logits cache"
    w1 = model.model.markov_head.markov_w1.weight
    if not base_logits.dtype == cache.values.dtype == w1.dtype == torch.bfloat16:
        return f"logits {base_logits.dtype}, cache {cache.values.dtype}, markov_w1 {w1.dtype}"
    return None


def _vllm_position(spec, base_logits, bias, idx_map, sample_pos, out_tokens, i):
    """vLLM 0.35.0's loop body past its bias GEMM at position ``i``: the token sampled with the bias fused and
    written, then its Markov embedding, the next position's (none past the last)."""
    draft_sampled_i = spec._sample_logits(base_logits[:, i], idx_map[:, i], sample_pos[:, i], i, bias)
    out_tokens[:, i] = draft_sampled_i
    return spec.model.markov_embed(draft_sampled_i) if i + 1 < base_logits.shape[1] else None


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_sequential",
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_markov_chain",
    versions=("0.35.0",),
)
def _sample_markov_chain(
    self, base_logits, hidden, prev, idx_map, sample_pos, out_tokens, *, prev_indices=None
):
    """``_sample_markov_chain`` with each position past its bias GEMM the op where it serves; None, as vLLM's
    returns with no confidence head."""
    why = _declined(self, base_logits, prev_indices)
    if why is not None:
        _LOGGER.debug("minimax_m3_dspark_markov_step declines: %s", why)
        return FallbackReason.OUT_OF_CONTRACT
    n_reqs, n_spec, vocab = base_logits.shape
    w1 = self.model.model.markov_head.markov_w1.weight
    cache = self.draft_logits.values

    def args(bias, i):
        return dict(
            base_logits=base_logits,
            bias=bias,
            idx_map=idx_map,
            sample_pos=sample_pos,
            temperature=self.temperature,
            seeds=self.seeds,
            markov_w1=w1,
            draft_logits=cache,
            out_tokens=out_tokens,
            step=i,
        )

    # whether the op serves the call's shapes, asked on a bias of the GEMM's shape before anything launches
    serving = minimax_m3_dspark_markov_step.serving(**args(base_logits.new_empty(n_reqs, vocab), 0))
    if isinstance(serving, FallbackReason):
        return serving
    # vLLM 0.35.0's loop from here, past each bias GEMM the op where it serves
    embed = self.model.markov_embed(prev[prev_indices])
    for i in range(n_spec):
        bias = self.model.markov_bias(embed)
        out = minimax_m3_dspark_markov_step(**args(bias, i))
        embed = (
            _vllm_position(self, base_logits, bias, idx_map, sample_pos, out_tokens, i)
            if isinstance(out, FallbackReason)
            else out
        )
    return None

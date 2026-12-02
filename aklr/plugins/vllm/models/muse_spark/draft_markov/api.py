# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.vllm.hook import vllm_route
from aklr.plugins.vllm.models.muse_spark.draft_markov.contract import MUSE_SPARK_DRAFT_MARKOV

__all__ = ["muse_spark_draft_markov"]


@api(MUSE_SPARK_DRAFT_MARKOV)
def muse_spark_draft_markov(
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
): ...


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_sequential",
    "vllm.v1.worker.gpu.spec_decode.dspark.speculator.DSparkSpeculator._sample_markov_chain",
    versions=("0.34.0",),
)
def _markov_chain(self, base_logits, hidden, prev, idx_map, sample_pos, out_tokens):
    """The Markov rounds of a draft step as one op call: a launch a round instead of vLLM's
    embedding lookup, bias GEMM, add, output transform and sampler kernels of each round.
    vLLM's loop runs for every other draft than Muse Spark's replicated, probabilistic one."""
    model = self.model
    transform = getattr(model, "output_logit_transform_params", None)
    cache = self.draft_logits
    if (
        transform is None
        or getattr(model, "has_recurrent_markov_head", False)
        # the head reads each round's embedding, and the estimator each round's logits
        or self.use_confidence_head
        or self.acceptance_estimator is not None
        or self.draft_watermarker is not None
        or self.use_fp64_gumbel
        # a reduced draft vocabulary is scattered into the target's before sampling
        or self._d2t_scatter_index is not None
        # greedy drafts keep no logits; a batch-sharded cache maps its rows
        or cache is None
        or cache.row_mapping is not None
    ):
        return FallbackReason.OUT_OF_CONTRACT
    multiplier, soft_cap = transform()
    if soft_cap is None:
        return FallbackReason.OUT_OF_CONTRACT
    head = model.model.markov_head
    operands = (base_logits, head.markov_w1.weight, head.markov_w2.weight, prev)
    sampling = (sample_pos, self.temperature, self.seeds, cache.values)
    scalars = dict(multiplier=float(multiplier), soft_cap=float(soft_cap), out=out_tokens)
    # asked first, with the slots' shape and dtype alone: a call the op declines launches nothing
    reason = muse_spark_draft_markov.fallback_reason(
        *operands, idx_map.new_empty(idx_map.shape[0]), *sampling, **scalars
    )
    if reason is not None:
        return reason
    # a request's rounds share its slot
    result = muse_spark_draft_markov(*operands, idx_map[:, 0].contiguous(), *sampling, **scalars)
    # vLLM's loop returns the confidence head's output: None without one
    return result if isinstance(result, FallbackReason) else None

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's FP32 draft-logits cache left as each rank's vocabulary shard, a route with no op behind it.

Ergo's FP32 draft head runs the DSpark Markov steps on each rank's 32768 columns (vLLM's
``akr_markov_fp32.Fp32ShardedMarkov``, route ``ergo_draft_markov_sharded``). After the last step, inside the draft
step's CUDA graph, it all-gathers the steps' shards and copies the whole rows into a replicated FP32 cache
[max_reqs, 6, 262144] for the verify sampler: each rank receives 50 MB at concurrency 8 and 302 MB at 48 (122 and
689 µs of all-gather on 8 x MI355X), and writes as much again into the cache.

A verify step whose requests are all greedy reads none of it: AKLR's greedy verify (``verify_greedy``) runs vLLM's
rejection kernel without draft logits, as vLLM's own sampler does at temperature 0. So the route keeps the cache
sharded, as vLLM's BF16 draft head does (``akr_spec.draft_cache_sharded``): the Markov steps copy each rank's shard
into its own cache [max_reqs, 6, 32768] and gather nothing. A verify step that does read the draft distribution (a
request sampled at a temperature above 0, logprobs, a step the greedy verify declines) reaches vLLM's
``ErgoRejectionSampler`` with the sharded cache, which all-gathers the rows of that step's requests
(``gather_sharded_draft_logits``) before vLLM's rejection sampling: the rows the replicated cache held, bit for bit.
Whether a step gathers is thus decided where the step is verified, eagerly and alike on every rank, by the samplers
that decide it now; the draft step's graph is the same at every step.

The binding records the shard it left the cache as, and the chain's all-gather keeps its shards only after that: where
the binding left the cache replicated (the route turned off, or vLLM's chain not bound), the chain gathers as vLLM's
does. The chain's all-gather is never in a compiled region nor in a stretch the routes stand aside for, so the second
route is asked at every call (and capture) of it.
``AKLR_DISABLE=ergo_draft_cache_shard@1.0`` turns the routes off (they have no contract: the id names them for that
alone)."""

from __future__ import annotations

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the routes by
ROUTE_ID = "ergo_draft_cache_shard@1.0"

_SPEC = "vllm.models.ergo.amd.akr_spec"
_MARKOV = "vllm.models.ergo.amd.akr_markov_fp32"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
# the columns of this process's draft-logits cache where its latest binding made it a shard; empty where it is vLLM's
# replicated one
_SHARD: list[int] = []


@vllm_route(f"{_SPEC}._bind_markov", f"{_SPEC}._bind_fp32_markov", versions=(_ERGO_NIGHTLY,), group=ROUTE_ID)
def _bind_fp32_markov(spec, model, sharded):
    """vLLM's binding (load time, every rank); where it bound the FP32 chain, the draft-logits cache becomes this
    rank's shard, and the chain's ``vocab``, which its steps read only as the cache copy's column count, the
    shard's."""
    _SHARD.clear()
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    original(_bind_fp32_markov)(spec, model, sharded)
    chain = spec.akr_sharded_markov
    if chain is not None:
        from vllm.models.ergo.amd.akr_spec import draft_cache_sharded

        draft_cache_sharded(spec)
        chain.vocab = chain.vocab_local
        _SHARD[:] = [chain.vocab_local]
    return None


@vllm_route(
    f"{_MARKOV}.Fp32ShardedMarkov._steps",
    f"{_MARKOV}.tensor_model_parallel_all_gather",
    versions=(_ERGO_NIGHTLY,),
    group=ROUTE_ID,
)
def _all_gather(input_, dim=-1):
    """The chain's all-gather of the steps' shards: none where the binding made the draft-logits cache a shard as wide
    as they are, whose rows they are."""
    if _SHARD != [input_.shape[-1]]:
        return FallbackReason.OUT_OF_CONTRACT
    return input_

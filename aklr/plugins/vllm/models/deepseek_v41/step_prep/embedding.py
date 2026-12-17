# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The token embeddings of the target and the DSpark draft in one launch a rank, from the whole table every rank keeps
(vLLM's ``VocabParallelEmbedding``, which ``DeepseekV4Model.embed_input_ids`` and
``DSparkDeepseekV4Model.embed_input_ids`` call; the draft's is the target's).

With tensor parallelism each rank holds a shard of the vocabulary's rows. vLLM's embedding maps the ids into the
rank's shard (a compiled kernel), gathers the shard's rows (``F.embedding``), zeroes the rows of the ids other ranks
hold (``masked_fill_``), and all-reduces the ranks' rows: four launches, one a collective, in each model's CUDA graph
before its first layer. The all-reduce adds zeros to each token's row (its owner's), so it writes the row, but a -0.0
as 0.0. The route keeps the whole table on every rank (every rank's shard, gathered once: 1.3 GB for
DeepSeek-V4.1-Flash) and writes each token's row from it, a -0.0 as 0.0 and zeros for an id outside the vocabulary,
in one launch (``kernels.embedding``).

What the route takes away is a collective, so the ranks take it together or not at all. They decide at the first
call outside a CUDA graph capture (vLLM's profile run, before the KV cache is sized, so the table's memory is counted),
each step agreed over the TP group: that every rank could allocate the table; then, after the gather, that every
rank's launch leaves every byte vLLM's embedding (its all-reduce included) leaves for every id of the vocabulary and
for ids outside it. A call inside a capture before that, or after any rank said no, is vLLM's; so is every call of a
table that is not the vocabulary split over the TP group alone (no padding or added rows, unquantized 16-bit rows,
vLLM's reduction over the TP group), or of ids that are not one-dimensional integers.

``AKLR_DISABLE=deepseek_v41_embedding@1.0`` turns the route off (on every rank: the environment is the ranks')."""

from __future__ import annotations

import logging
import weakref

import torch

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__ = ["ROUTE_ID"]

# what AKLR_DISABLE names the route by
ROUTE_ID = "deepseek_v41_embedding@1.0"
_VERSIONS = ("0.35.0",)
_GROUP = "deepseek_v41.embedding"
_MODEL = "vllm.models.deepseek_v41.amd.model"
_DSPARK = "vllm.models.deepseek_v41.amd.dspark"
_CALLEES = (f"{_MODEL}.DeepseekV4Model.embed_input_ids", f"{_DSPARK}.DSparkDeepseekV4Model.embed_input_ids")
# the ids a launch of the check embeds
_CHECKED = 256
_LOGGER = logging.getLogger(__name__)
# by VocabParallelEmbedding: the whole table where the ranks keep it, else None
_TABLES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _split_over_the_tp_group(module) -> bool:
    """Whether ``module`` is the vocabulary's rows split over the TP group alone, as unquantized 16-bit rows: the same
    on every rank (the model's configuration)."""
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        UnquantizedEmbeddingMethod,
        VocabParallelEmbedding,
    )

    weight = getattr(module, "weight", None)
    return (
        isinstance(module, VocabParallelEmbedding)
        and module.tp_size > 1
        and not module.disable_tp
        and module.reduce_results
        and module.parallel_group is None
        and module.num_added_embeddings == 0
        and module.num_embeddings_padded == module.org_vocab_size
        and isinstance(module.quant_method, UnquantizedEmbeddingMethod)
        and isinstance(weight, torch.Tensor)
        and weight.dtype in (torch.bfloat16, torch.float16)
        and tuple(weight.shape) == (module.num_embeddings_per_partition, module.embedding_dim)
    )


def _everyone(group, said: bool) -> bool:
    """Whether every rank of the TP ``group`` said yes (a collective over its CPU group)."""
    flags = torch.tensor([int(said)], dtype=torch.int32)
    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group)
    return bool(flags.item())


def _same_for_every_id(model, module, table: torch.Tensor, dtype: torch.dtype) -> bool:
    """Whether the launch leaves every byte vLLM's embedding leaves, for every id of the vocabulary and ids outside
    it."""
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    vllms = original(_embed, f"{type(model).__module__}.{type(model).__qualname__}.embed_input_ids")
    vocab = module.org_vocab_size
    ids = torch.cat([torch.arange(vocab), torch.tensor([-1, vocab])]).to(dtype=dtype, device=table.device)
    for chunk in ids.split(_CHECKED):
        theirs, ours = vllms(model, chunk), kernels.embedding(table, chunk)
        if theirs.shape != ours.shape or not torch.equal(theirs.view(torch.uint8), ours.view(torch.uint8)):
            return False
    return True


def _kept(model, module, dtype: torch.dtype) -> torch.Tensor | None:
    """The whole table, where every rank keeps it and its launch leaves vLLM's bytes on every rank; collectives over
    the TP group, which every rank reaches at the same call."""
    from vllm.distributed import get_tp_group

    group = get_tp_group()
    if not _split_over_the_tp_group(module) or group.world_size != module.tp_size:
        return None
    try:
        table = torch.empty(
            (module.num_embeddings_padded, module.embedding_dim),
            dtype=module.weight.dtype,
            device=module.weight.device,
        )
    except torch.OutOfMemoryError:
        table = None
    if not _everyone(group, table is not None):
        return None
    torch.distributed.all_gather_into_tensor(table, module.weight.contiguous(), group=group.device_group)
    if not _everyone(group, _same_for_every_id(model, module, table, dtype)):
        _LOGGER.warning(
            "aklr DeepSeek-V4.1 embedding in one launch from the whole table differs from vLLM's on a rank; "
            "vLLM's embedding runs"
        )
        return None
    _LOGGER.info(
        "aklr keeps DeepSeek-V4.1's whole embedding table on each rank (%.2f GB) and embeds in one launch",
        table.numel() * table.element_size() / 1e9,
    )
    return table


@vllm_route(f"{_MODEL}.DeepseekV4Model.forward", _CALLEES[0], versions=_VERSIONS, group=_GROUP)
@vllm_route(f"{_DSPARK}.DSparkDeepseekV4Model.forward", _CALLEES[1], versions=_VERSIONS, group=_GROUP)
def _embed(self, input_ids):
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    module = getattr(self, "embed_tokens", None)
    if (
        f"{type(self).__module__}.{type(self).__qualname__}.embed_input_ids" not in _CALLEES
        or module is None
        or not isinstance(input_ids, torch.Tensor)
        or input_ids.dim() != 1
        or input_ids.dtype not in (torch.int32, torch.int64)
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if module not in _TABLES:
        if torch.cuda.is_current_stream_capturing():
            # decided at an eager call: none inside a capture
            return FallbackReason.OUT_OF_CONTRACT
        _TABLES[module] = _kept(self, module, input_ids.dtype)
    table = _TABLES[module]
    if table is None or input_ids.device != table.device:
        return FallbackReason.OUT_OF_CONTRACT
    from aklr.plugins.vllm.models.deepseek_v41.step_prep import kernels

    return kernels.embedding(table, input_ids)

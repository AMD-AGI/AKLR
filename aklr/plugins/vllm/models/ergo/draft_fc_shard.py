# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft fc under TP8 as each rank's eighth of its output columns and an all-gather, a route with no op
behind it.

The draft's fc (``DFlashQwen3Model.fc``, 40960 -> 8192, once a draft step on the target's concatenated hidden
states) is a ``ReplicatedLinear``: every rank reads the whole 640 MiB weight and computes the same rows, 101 us of
the draft step at concurrency 1 as AKLR's GEMM serves it. Here rank r multiplies its 1024 output columns (rows
r * 1024 .. r * 1024 + 1023 of vLLM's weight, a view: the weight stays whole on every rank, loaded as vLLM loads it)
with vLLM's own unquantized GEMM, and the TP group's all-gather hands every rank the whole output: an eighth of the
weight read, each column's dot products over the whole K in one GEMM as before, and bf16 values moved, not summed.
AKLR shards Muse Spark's fc the same way (``muse_spark_tp_shard@1.0``) on its own callers and release.

It shards the context rows of the draft step's CUDA graph (``_prepare_graph_forward``) at the row counts
SHARDED_ROWS lists; vLLM's whole fc takes any other call. A rank that sharded while another did not would wait in
the all-gather, so the decision reads what every rank has alike (the rows, the fc, the TP size) and a verdict they
agree on: a row count's first call, eager (the draft's graphs are warmed before they are captured), computes the
shard and the whole fc, and the ranks exchange whether theirs agreed. This is the one guard against rows that differ
by rank, whose gather would put other rows' columns beside a rank's own; a first call inside a capture keeps the
whole fc. ``AKLR_DISABLE=ergo_draft_fc_shard@1.0`` turns the route off (it has no contract: the id names it for that
alone)."""

from __future__ import annotations

import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["ROUTE_ID", "SHARDED_ROWS"]

_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_draft_fc_shard@1.0"
_DFLASH = "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
_TP_SIZE = 8
# the fc's weight: (output, input) columns
_SHAPE = (8192, 40960)
# the draft step's context rows (7 a request) at which the shard and its all-gather beat the whole fc: the daily
# recipe's concurrencies 1, 2, 8, 16 and 48
SHARDED_ROWS = frozenset({7, 14, 56, 112, 336})
# the attribute of the fc's weight that holds its verdicts (rows -> whether the ranks agreed), so that a model loaded
# again is checked again and nothing outlives it
_VERDICTS = "_aklr_fc_shard_verdicts"


@vllm_route(
    f"{_SPECULATOR}._prepare_graph_forward", f"{_DFLASH}.combine_hidden_states", versions=(_ERGO_NIGHTLY,)
)
def _combine_hidden_states(self, hidden_states):
    """The draft step's context rows through the fc: this rank's 1024 columns and the TP group's all-gather where
    the ranks agreed at the row count's first call that it is the whole fc; vLLM's whole fc otherwise."""
    if ROUTE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    model = getattr(self, "model", None)
    fc = getattr(model, "fc", None)
    if (
        type(fc).__name__ != "ReplicatedLinear"
        # the shard is handed to the method with a stand-in layer that has a weight alone
        or type(getattr(fc, "quant_method", None)).__name__ != "UnquantizedLinearMethod"
        or not model.use_aux_hidden_state
        or fc.bias is not None
        or tuple(fc.weight.shape) != _SHAPE
        or fc.weight.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows = hidden_states.shape[0]
    if rows not in SHARDED_ROWS:
        return FallbackReason.NO_WORKLOAD
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size != _TP_SIZE:
        return FallbackReason.OUT_OF_CONTRACT
    width = _SHAPE[0] // _TP_SIZE
    shard = SimpleNamespace(weight=fc.weight.narrow(0, tp.rank_in_group * width, width))

    def sharded(x):
        return _all_gather(tp, fc.quant_method.apply(shard, x, None))

    verdicts = getattr(fc.weight, _VERDICTS, None)
    if verdicts is None:
        verdicts = {}
        setattr(fc.weight, _VERDICTS, verdicts)
    if rows not in verdicts:
        if torch.cuda.is_current_stream_capturing():
            # the first call is checked against the whole fc, which a capture must not record
            return FallbackReason.NOT_WARMED
        # a warm-up's buffers may hold nothing yet, and zeros agree with anything
        x = hidden_states if hidden_states.any() else _probe(hidden_states)
        ok = _agrees(sharded(x), F.linear(x, fc.weight))
        flags = [None] * dist.get_world_size(tp.cpu_group)
        dist.all_gather_object(flags, ok, group=tp.cpu_group)
        verdicts[rows] = all(flags)
        if not verdicts[rows]:
            _LOGGER.warning(
                "aklr Ergo: the sharded draft fc of %d rows differs from the whole one on some TP rank", rows
            )
    if not verdicts[rows]:
        return FallbackReason.INACCURATE
    return sharded(hidden_states)


def _all_gather(tp, shard: torch.Tensor) -> torch.Tensor:
    """The ranks' column blocks side by side: aiter's all-gather where vLLM's TP communicator has it for the block (it
    reads a captured graph's block in place, where vLLM's TP all-gather stages it through a copy), else vLLM's."""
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


def _probe(x: torch.Tensor) -> torch.Tensor:
    """Rows of x's shape the same on every rank: row i, column j holds ((7 i + j) mod 13 - 6) / 8."""
    period = torch.arange(13, device=x.device)[:, None] * 7
    columns = torch.arange(x.shape[1], device=x.device)[None, :]
    return (((period + columns) % 13 - 6) / 8).to(x.dtype)[torch.arange(x.shape[0], device=x.device) % 13]


def _agrees(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether ours is the whole fc within bf16 roundings, compared in float64: 2**-7 of each value plus 2**-5 of its
    row's rms (another rank's rows, or a block out of place, are off by whole values); nothing agrees with a value
    that is not finite."""
    a, b = ours.double(), theirs.double()
    if a.shape != b.shape or not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        return False
    rms = b.square().mean(-1, keepdim=True).sqrt()
    return bool(((a - b).abs() <= 2.0**-7 * b.abs() + 2.0**-5 * rms).all())

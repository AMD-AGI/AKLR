# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's DSpark draft fc under TP8 as each rank's eighth of its output columns, or of a prefill's rows, and an
all-gather, a route with no op behind it.

The draft's fc (``DFlashQwen3Model.fc``, 40960 -> 8192, once a draft step on the target's concatenated hidden
states) is a ``ReplicatedLinear``: every rank reads the whole 640 MiB weight and computes the same rows, 101 us of
the draft step at concurrency 1 as AKLR's GEMM serves it. Here rank r multiplies its 1024 output columns (rows
r * 1024 .. r * 1024 + 1023 of vLLM's weight, a view: the weight stays whole on every rank, loaded as vLLM loads it)
with vLLM's own unquantized GEMM, and the TP group's all-gather hands every rank the whole output: an eighth of the
weight read, each column's dot products over the whole K in one GEMM as before, and bf16 values moved, not summed.
AKLR shards Muse Spark's fc the same way (``muse_spark_tp_shard@1.0``) on its own callers and release.

It shards the context rows of the draft step's CUDA graph (``_prepare_graph_forward``) at the row counts
SHARDED_ROWS lists. A step's prefill reaches the fc eagerly (``_store_hidden_states``, the rows outside the graph:
every new token of the step, up to vLLM's batched-token budget), where the GEMM is bound by its arithmetic, not its
weight: from ROW_SPLIT_FROM rows each rank multiplies its eighth of the rows by the whole weight with vLLM's GEMM,
the last rank's eighth padded with zero rows, and the TP group's all-gather of the rows hands every rank the whole
output, each row computed by the whole fc as before (on 8 x MI355X, eager, the slowest rank's: 0.48 against 0.21 ms
at 1024 rows, 16.3 against 3.1 ms at 32640, the GEMM 1.7 and the all-gather 1.3 of it). vLLM's whole fc takes any
other call, and any capture of that many rows. A rank that split while another did not would wait in the
all-gather, so the decision reads what every rank has alike (the rows, the fc, the TP size) and a verdict they agree
on: a sharded row count's first call, and the row split's first call on its first ROW_SPLIT_FROM rows, eager (the
draft's graphs are warmed before they are captured), compute the split and the whole fc, and the ranks exchange
whether theirs agreed. This is the one guard against rows that differ by rank, whose gather would put other ranks'
values beside a rank's own; a first call inside a capture keeps the whole fc.
``AKLR_DISABLE=ergo_draft_fc_shard@1.0`` turns the route off (it has no contract: the id names it for that alone)."""

from __future__ import annotations

import functools
import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import vllm_route

__all__ = ["ROUTE_ID", "ROW_SPLIT_FROM", "SHAPE", "SHARDED_ROWS"]

_LOGGER = logging.getLogger(__name__)
# what AKLR_DISABLE names the route by
ROUTE_ID = "ergo_draft_fc_shard@1.0"
_DFLASH = "vllm.model_executor.models.qwen3_dflash.DFlashQwen3ForCausalLM"
_SPECULATOR = "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator"
# the ROCm nightly 44d15cc4 with Ergo's AMD path (vllm/vllm-openai-rocm:amazon-fmr-ergo-36a9c105)
_ERGO_NIGHTLY = "0.35.0rc1.dev928"
_TP_SIZE = 8
# the fc's weight: (output, input) columns
SHAPE = (8192, 40960)
# the draft step's context rows (7 a request) at which the shard and its all-gather beat the whole fc: the daily
# recipe's concurrencies 1, 2, 8, 16 and 48
SHARDED_ROWS = frozenset({7, 14, 56, 112, 336})
# the fewest rows split by rows, a step's prefill: the fewest the 8-GPU bench timed, 2.22x vLLM's whole fc there
ROW_SPLIT_FROM = 1024
# the attribute of the fc's weight that holds its verdicts (rows -> whether the ranks agreed), so that a model loaded
# again is checked again and nothing outlives it
_VERDICTS = "_aklr_fc_shard_verdicts"
# the verdicts' key of the row split, whatever the rows
_BY_ROWS = "by rows"


@vllm_route(
    f"{_SPECULATOR}._prepare_graph_forward", f"{_DFLASH}.combine_hidden_states", versions=(_ERGO_NIGHTLY,)
)
def _combine_hidden_states(self, hidden_states):
    """The draft's context rows through the fc: at a sharded row count this rank's 1024 columns, from ROW_SPLIT_FROM
    rows (eager) this rank's eighth of the rows, and the TP group's all-gather, where the ranks agreed at the first
    call that it is the whole fc; vLLM's whole fc otherwise."""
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
        or tuple(fc.weight.shape) != SHAPE
        or fc.weight.dtype != torch.bfloat16
        or hidden_states.dim() != 2
        or hidden_states.dtype != torch.bfloat16
    ):
        return FallbackReason.OUT_OF_CONTRACT
    rows = hidden_states.shape[0]
    by_rows = rows not in SHARDED_ROWS and rows >= ROW_SPLIT_FROM
    if rows not in SHARDED_ROWS and not by_rows:
        return FallbackReason.NO_WORKLOAD
    from vllm.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size != _TP_SIZE:
        return FallbackReason.OUT_OF_CONTRACT
    if by_rows:
        if torch.cuda.is_current_stream_capturing():
            # a step's prefill is eager: a graph of this many rows keeps vLLM's fc
            return FallbackReason.OUT_OF_CONTRACT
        key, split = _BY_ROWS, functools.partial(_row_split, tp, fc)
    else:
        width = SHAPE[0] // _TP_SIZE
        shard = SimpleNamespace(weight=fc.weight.narrow(0, tp.rank_in_group * width, width))

        def split(x):
            return _all_gather(tp, fc.quant_method.apply(shard, x, None))

        key = rows
    verdicts = getattr(fc.weight, _VERDICTS, None)
    if verdicts is None:
        verdicts = {}
        setattr(fc.weight, _VERDICTS, verdicts)
    if key not in verdicts:
        if torch.cuda.is_current_stream_capturing():
            # the first call is checked against the whole fc, which a capture must not record
            return FallbackReason.NOT_WARMED
        x = hidden_states[:ROW_SPLIT_FROM] if by_rows else hidden_states
        # a warm-up's buffers may hold nothing yet, and zeros agree with anything; nor may they hold finite values
        # (vLLM's dummy runs), and nothing agrees with a value that is not: then every rank checks the probe, rows alike
        # on every rank, where any rank's rows are so (a rank on its own rows beside another on the probe would agree on
        # nothing). The probe does not see rows that differ by rank; the first call at a row count with finite rows of
        # its own does (7 rows on the daily recipe: the ranks' rows come from one path whatever the row count)
        need = ("probe", not (bool(x.any()) and bool(torch.isfinite(x).all())))
        needs = [None] * dist.get_world_size(tp.cpu_group)
        dist.all_gather_object(needs, need, group=tp.cpu_group)
        probed = any(n[1] for n in needs)
        x = _probe(x) if probed else x
        ours, theirs = split(x), F.linear(x, fc.weight)
        ok = _agrees(ours, theirs)
        flags = [None] * dist.get_world_size(tp.cpu_group)
        dist.all_gather_object(flags, ok, group=tp.cpu_group)
        verdicts[key] = all(flags)
        if verdicts[key]:
            # the served evidence a row count has (the plugin's trace line names the route, not the rows), once a
            # row count and process; at warning level, as vLLM's logging shows AKLR's
            _LOGGER.warning(
                "aklr Ergo: the split draft fc (%s) agrees with the whole one on every TP rank, checked on %s",
                "rows" if by_rows else f"{rows} rows sharded by columns",
                "the probe" if probed else "the rows",
            )
        else:
            _LOGGER.warning(
                "aklr Ergo: the split draft fc (%s) differs from the whole one on some TP rank (this rank: %s)",
                "rows" if by_rows else f"{rows} rows sharded by columns",
                _disagreement(ours, theirs),
            )
    if not verdicts[key]:
        return FallbackReason.INACCURATE
    return split(hidden_states)


def _row_split(tp, fc, x: torch.Tensor) -> torch.Tensor:
    """This rank's eighth of x's rows (the last rank's padded with zero rows) through vLLM's whole fc, and the TP
    group's all-gather of the ranks' rows, cut back to x's."""
    part = -(-x.shape[0] // _TP_SIZE)
    own = fc.quant_method.apply(fc, x[tp.rank_in_group * part : (tp.rank_in_group + 1) * part], None)
    if own.shape[0] < part:
        own = F.pad(own, (0, 0, 0, part - own.shape[0]))
    return tp.all_gather(own, 0)[: x.shape[0]]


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


def _disagreement(ours: torch.Tensor, theirs: torch.Tensor) -> str:
    """Why _agrees said no on this rank, for the log: agrees (another rank did not), a shape, a value not finite, or
    the values (the largest difference against its bound)."""
    if ours.shape != theirs.shape:
        return f"shapes {tuple(ours.shape)} and {tuple(theirs.shape)}"
    for name, t in (("the split's", ours), ("the whole fc's", theirs)):
        if not bool(torch.isfinite(t).all()):
            return f"{name} output not finite"
    if _agrees(ours, theirs):
        return "agrees"
    a, b = ours.double(), theirs.double()
    bound = _bound(b)
    i = int(((a - b).abs() - bound).argmax())
    return f"values: |difference| {float((a - b).abs().flatten()[i]):.3g} against a bound {float(bound.flatten()[i]):.3g}"


def _agrees(ours: torch.Tensor, theirs: torch.Tensor) -> bool:
    """Whether ours is the whole fc within bf16 roundings, compared in float64: 2**-7 of each value plus 2**-5 of its
    row's rms (another rank's rows, or a block out of place, are off by whole values); nothing agrees with a value
    that is not finite."""
    a, b = ours.double(), theirs.double()
    if a.shape != b.shape or not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
        return False
    return bool(((a - b).abs() <= _bound(b)).all())


def _bound(b: torch.Tensor) -> torch.Tensor:
    """_agrees' bound on |ours - theirs| (float64): 2**-7 of each value plus 2**-5 of its row's rms."""
    return 2.0**-7 * b.abs() + 2.0**-5 * b.square().mean(-1, keepdim=True).sqrt()

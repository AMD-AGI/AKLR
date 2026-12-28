# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3's and K3.1's DSpark context projection on vLLM 0.35.0, split over the TP ranks.

The draft's ``combine_hidden_states`` projects the target's hidden states of five layers side by side (35840 wide) to
the draft's width with ``context_proj``, a ``ReplicatedLinear``: every rank reads its whole 514 MB weight for the few
rows of a step, a read bound by memory bandwidth. Here a rank multiplies its own rows of the weight (1/TP of the output
columns), the TP group all-gathers the columns, and vLLM's RMS norm follows. It takes a step's rows only (64 at most):
a prefill's context stays vLLM's.

The GEMM is aiter's ``gemm_a16w16`` on a rank's columns: each output is the same sum over the 35840 inputs in another
kernel's order (on one MI355X its error against float64 is 0.53 of the whole GEMM's). The first eager call at a count of
rows checks the split against vLLM's on rows of its own (the staging buffer a graph warms up on is all zeros) and the
ranks agree; a graph capture takes only counts so checked. ``AKLR_DISABLE=kimi_k3_dspark_context_proj@1.0`` keeps
vLLM's."""

from __future__ import annotations

import logging
import math
import weakref

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm.hook import original, vllm_route

__all__: list[str] = []

_LOGGER = logging.getLogger(__name__)
_DISABLE_ID = "kimi_k3_dspark_context_proj@1.0"
_MAX_ROWS = 64
# a gross-error floor: the split's columns are vLLM's sums in another order
_FLOOR_DB = 40.0
_SEEN: set[str] = set()
# a draft model -> rows -> whether every rank found the split vLLM's at its first eager call at them
_VERDICTS: weakref.WeakKeyDictionary[object, dict[int, bool]] = weakref.WeakKeyDictionary()


def _once(message: str) -> None:
    if message not in _SEEN:
        _SEEN.add(message)
        _LOGGER.warning("aklr DSpark context projection %s", message)


def _split(model):
    """(the TP group, context_proj's weight) where the projection can be split over the group, or None."""
    from vllm.distributed import get_tp_group
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    proj = model.model.context_proj
    tp = get_tp_group()
    weight = getattr(proj, "weight", None)
    if (
        tp.world_size < 2
        or not isinstance(proj.quant_method, UnquantizedLinearMethod)
        or getattr(proj, "bias", None) is not None
        or weight is None
        or weight.dim() != 2
        or weight.dtype != torch.bfloat16
        or not weight.is_contiguous()
        or weight.shape[0] % tp.world_size
    ):
        return None
    return tp, weight


def _all_gather(tp, shard):
    """The ranks' shards side by side along the last dim: aiter's all-gather where vLLM's TP communicator has it for
    the shard (it reads a captured graph's shard in place), else vLLM's."""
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


def _sharded(model, tp, weight, x):
    """context_norm(context_proj(x)) with each rank's GEMM on its own output columns."""
    from aiter.tuned_gemm import gemm_a16w16

    width = weight.shape[0] // tp.world_size
    local = gemm_a16w16(x, weight.narrow(0, tp.rank_in_group * width, width))
    return model.model.context_norm(_all_gather(tp, local))


def _db(ours, theirs) -> float:
    error = (ours.float() - theirs.float()).square().sum().item()
    signal = theirs.float().square().sum().item()
    if not error:
        return float("inf")
    return 10 * math.log10(signal / error) if signal else float("-inf")


def _check(model, tp, weight, rows: int) -> bool:
    """Whether every rank's split of ``rows`` rows of the same made-up input is vLLM's projection of them."""
    probe = torch.randn(rows, weight.shape[1], generator=torch.Generator().manual_seed(rows))
    probe = probe.to(device=weight.device, dtype=weight.dtype)
    db = _db(_sharded(model, tp, weight, probe), original(_combine_hidden_states)(model, probe))
    agreed = _all_ranks(db >= _FLOOR_DB, tp.cpu_group)
    if tp.rank_in_group == 0:
        state = "serves" if agreed else "stays vLLM's at"
        _once(f"{state} {rows} rows: {db:.1f} dB against vLLM's, split over {tp.world_size} ranks")
    return agreed


def _all_ranks(ok: bool, cpu_group) -> bool:
    """Whether every rank of ``cpu_group`` (None: this rank alone) passed ``ok``; every rank calls it."""
    if cpu_group is None:
        return ok
    flags = [None] * dist.get_world_size(cpu_group)
    dist.all_gather_object(flags, ok, group=cpu_group)
    return all(flags)


@vllm_route(
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator.DFlashSpeculator._prepare_graph_forward",
    "vllm.models.kimi_k3.nvidia.dspark_mla.K3DSparkForCausalLM.combine_hidden_states",
    versions=("0.35.0",),
)
def _combine_hidden_states(self, hidden_states):
    """The draft's context rows: a rank's columns of the projection and an all-gather, at a step's rows; vLLM's
    otherwise. Every decision reads what the ranks have alike."""
    if _DISABLE_ID in env.disabled_contracts():
        return FallbackReason.DISABLED
    split = _split(self)
    if split is None:
        return FallbackReason.OUT_OF_CONTRACT
    tp, weight = split
    x = hidden_states
    if (
        x.dim() != 2
        or x.dtype != torch.bfloat16
        or x.shape[1] != weight.shape[1]
        or not 1 <= x.shape[0] <= _MAX_ROWS
    ):
        return FallbackReason.NO_WORKLOAD
    rows = x.shape[0]
    verdicts = _VERDICTS.setdefault(self, {})
    if rows not in verdicts:
        if torch.cuda.is_current_stream_capturing():
            return FallbackReason.NOT_WARMED
        verdicts[rows] = _check(self, tp, weight, rows)
    if not verdicts[rows]:
        return FallbackReason.INACCURATE
    return _sharded(self, tp, weight, x)

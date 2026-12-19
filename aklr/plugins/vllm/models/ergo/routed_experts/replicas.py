# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The replicas of other ranks' experts a rank holds (each MoE layer's replica table: ``heat4.py``, or
``heat4_relabel.py`` where ``ergo_expert_relabel`` renumbered the layer's experts (``rep_table``), read as
``balance.py`` reads it), and the route that makes them where vLLM prepares a MoE layer's experts for amd_kernels.

vLLM hands each MoE layer's loaded experts to amd_kernels once (``AkrExperts.prepare``, from
``ErgoMoE._prepare_amd_kernels``). The route lets amd_kernels prepare them as before; then the ranks of the EP group
agree (an all_gather on its CPU side) and, only if every rank's experts are ready for amd_kernels and are the
contiguous block ``balance.py`` assumes, the block of the rank's place in torch.distributed's default group (the rank
``ergo_routed_experts_balanced`` takes), the TP group is those ranks, and the layer has a replica table, exchange the
replicated experts: each rank broadcasts its own experts other ranks also hold, as amd_kernels reads them (the
AITER-shuffled MXFP4 rows and their e8m0 scales, copied as they are) with their output norm scales, over the TP group's
device communicator, and every rank keeps the ones its replica slots name, in their order. Broadcasts on a
communicator vLLM already holds open no point-to-point connections, whose per-peer buffers the device would keep
outside torch's allocator, off the KV cache. Otherwise no rank holds replicas of the layer. ``replicas_of`` finds a
layer's replicas from the weights amd_kernels hands its experts' call."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from aklr.core.platform import env
from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.ergo import expert_relabel as relabel
from aklr.plugins.vllm.models.ergo.routed_experts import balance as b
from aklr.plugins.vllm.models.ergo.routed_experts import heat4, heat4_relabel

# vLLM's ROCm nightly 44d15cc4 with Ergo's AMD model
_VERSIONS = ("0.35.0rc1.dev928",)
_REPLICAS: dict[int, Replicas] = {}  # by the data pointer of the layer's w1
_BALANCED = "ergo_routed_experts_balanced@1.0"  # the only op that reads the replicas


@dataclass(frozen=True)
class Replicas:
    """A layer's replicas on this rank, in its replica slots' order (``rep_ids``, the layer's replica table, on the
    device), laid out as amd_kernels holds the rank's own: w1 ``[n, I, H / 2]``, w1_scale ``[n * I, H / 32]``, w2
    ``[n, H, I / 2]``, w2_scale ``[n * H, I / 32]``; and norm_scale ``[balance.LOCAL + n, H]``, the output norm scales
    of the rank's own experts, then of its replicas, as ``ergo_routed_experts_balanced`` reads them; cpu_group, the
    EP group's CPU side, where the ranks agree on each call's verdict (None: this rank alone)."""

    owner: int
    rep_ids: torch.Tensor
    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    norm_scale: torch.Tensor
    cpu_group: object = None


def replicas_of(w) -> Replicas | None:
    """The replicas of the layer whose experts amd_kernels holds as ``w``, if the ranks made them."""
    return _REPLICAS.get(w.w1.data_ptr())


def _per_expert(w, norm_scale) -> tuple[torch.Tensor, ...]:
    """w's four tensors and the norm scales, the expert first: ``[experts, ...]``."""
    n = w.w1.shape[0]
    return (
        w.w1,
        w.w1_scale.view(n, -1, w.w1_scale.shape[-1]),
        w.w2,
        w.w2_scale.view(n, -1, w.w2_scale.shape[-1]),
        norm_scale,
    )


def exchange(w, norm_scale, owner: int, rep_ids: tuple[int, ...], group, cpu_group=None) -> Replicas:
    """Every rank of ``group`` (the 8 ranks, a rank's global rank its owner index) at once: each owner broadcasts its
    experts (owner ``o`` owns experts ``[32 * o, 32 * o + 32)``) that ``rep_ids`` gives other ranks, in the table's
    order, and this rank (``owner``) returns the replicas its slots name, with ``cpu_group`` (the group's CPU side) for
    the verdicts."""
    n = len(rep_ids) // b.RANKS
    mine = _per_expert(w, norm_scale)
    out = [torch.empty((n, *t.shape[1:]), dtype=t.dtype, device=t.device) for t in mine]
    for o in range(b.RANKS):
        # o's experts other ranks hold
        held = [i for i, e in enumerate(rep_ids) if e // b.LOCAL == o and i // n != o]
        if not held:
            continue
        if o == owner:
            bufs = [t[[rep_ids[i] - b.LOCAL * o for i in held]].contiguous() for t in mine]
        else:
            bufs = [torch.empty((len(held), *t.shape[1:]), dtype=t.dtype, device=t.device) for t in mine]
        for buf in bufs:
            dist.broadcast(buf, src=o, group=group)
        for k, i in enumerate(held):
            if i // n == owner:
                for o_t, buf in zip(out, bufs, strict=True):
                    o_t[i % n] = buf[k]
    w1, s1, w2, s2, norm = out
    ids = torch.tensor(rep_ids, dtype=torch.int32, device=w.w1.device)
    return Replicas(
        owner, ids, w1, s1.flatten(0, 1), w2, s2.flatten(0, 1), torch.cat((norm_scale, norm)), cpu_group
    )


def balanced_on() -> bool:
    """Whether AKLR_DISABLE leaves ``ergo_routed_experts_balanced`` on: with it off no rank exchanges replicas, so
    the layer's memory and its experts' calls are V1's."""
    return not env.all_disabled() and _BALANCED not in env.disabled_contracts()


def rep_table(moe, layer: int) -> tuple[int, ...] | None:
    """MoE decoder layer ``layer``'s replica table in the numbers its experts were loaded under: ``heat4``'s for the
    checkpoint's numbering; ``heat4_relabel``'s where ``ergo_expert_relabel`` renumbered the layer (its route's own
    conditions: not disabled, no redundant experts, the layer in a whole placement), None if that placement is not the
    one ``heat4_relabel`` was picked under: no replicas rather than replicas of the wrong experts."""
    if not 1 <= layer <= len(heat4.REP_IDS):
        return None
    relabeled = (
        relabel.ROUTE_ID not in env.disabled_contracts()
        and not getattr(moe, "n_redundant_experts", 0)
        and getattr(moe, "n_physical_experts", 256) == 256
        and relabel.old_of_new(layer) is not None
    )
    if not relabeled:
        return heat4.REP_IDS[layer - 1]
    if relabel.table.LAYERS_MD5 != heat4_relabel.PLACEMENT_LAYERS_MD5:
        return None
    return heat4_relabel.REP_IDS[layer - 1]


def agree(ready: bool, group) -> bool:
    """Whether every rank of ``group`` is ready: the same answer on every rank."""
    answers = [None] * dist.get_world_size(group)
    dist.all_gather_object(answers, ready, group=group)
    return all(answers)


@vllm_route(
    "vllm.models.ergo.amd.moe.ErgoMoE._prepare_amd_kernels",
    "vllm.models.ergo.amd.ops.moe.AkrExperts.prepare",
    versions=_VERSIONS,
    group="ergo_ep_balance",
)
def _prepare(cls, moe, experts, reason):
    """amd_kernels' experts of the layer as vLLM prepares them, then this rank's replicas of the other ranks' experts,
    if every rank of the EP group is ready and the layer has a replica table."""
    from vllm.distributed import get_ep_group, get_tp_group
    from vllm.model_executor.models.utils import extract_layer_index

    akr = original(_prepare)(cls, moe, experts, reason)
    group, tp = get_ep_group(), get_tp_group()
    layer = extract_layer_index(moe.experts.layer_name)  # the decoder layer: MoE layers 1..63
    ready = (
        akr is not None
        and group.world_size == b.RANKS
        # the broadcasts' communicator: the 8 ranks, global rank o owner o
        and tp.ranks == list(range(b.RANKS))
        and akr.weights.w1.shape[0] == b.LOCAL
        and akr.offset == b.LOCAL * dist.get_rank()  # the balanced op's rank: its default-group rank
        and (rep := rep_table(moe, layer)) is not None
        and balanced_on()
    )
    if agree(ready, group.cpu_group):
        _REPLICAS[akr.weights.w1.data_ptr()] = exchange(
            akr.weights, akr.norm_scale, akr.offset // b.LOCAL, rep, tp.device_group, group.cpu_group
        )
    return akr

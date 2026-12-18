# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The replicas of other ranks' experts (``balance.py``'s static map) a rank holds, and the route that makes them where
vLLM prepares a MoE layer's experts for amd_kernels.

vLLM hands each MoE layer's loaded experts to amd_kernels once (``AkrExperts.prepare``, from
``ErgoMoE._prepare_amd_kernels``). The route lets amd_kernels prepare them as before; then the ranks of the EP group
agree (an all_gather on its CPU side) and, only if every rank's experts are ready for amd_kernels and are the
contiguous block ``balance.py`` assumes, the block of the rank's place in torch.distributed's default group (the rank
``ergo_routed_experts_balanced`` takes), exchange the replicated experts: each rank sends every replicated expert of
its own to the rank that also holds it, as amd_kernels reads it (the AITER-shuffled MXFP4 rows and their e8m0 scales,
copied as they are) with its output norm scale, and keeps what it receives, in ``balance.replicas``' order. Otherwise
no rank holds replicas of the layer. ``replicas_of`` finds a layer's replicas from the weights amd_kernels hands its
experts' call."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from aklr.plugins.vllm.hook import original, vllm_route
from aklr.plugins.vllm.models.ergo.routed_experts import balance as b

# vLLM's ROCm nightly 44d15cc4 with Ergo's AMD model
_VERSIONS = ("0.35.0rc1.dev928",)
_REPLICAS: dict[int, Replicas] = {}  # by the data pointer of the layer's w1


@dataclass(frozen=True)
class Replicas:
    """A layer's replicas on this rank, ``balance.REPLICATED`` experts in ``balance.replicas(owner)``'s order, laid
    out as amd_kernels holds the rank's own: w1 ``[n, I, H / 2]``, w1_scale ``[n * I, H / 32]``, w2 ``[n, H, I / 2]``,
    w2_scale ``[n * H, I / 32]``; and norm_scale ``[balance.LOCAL + n, H]``, the output norm scales of the rank's own
    experts, then of its replicas, as ``ergo_routed_experts_balanced`` reads them."""

    owner: int
    w1: torch.Tensor
    w1_scale: torch.Tensor
    w2: torch.Tensor
    w2_scale: torch.Tensor
    norm_scale: torch.Tensor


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


def exchange(w, norm_scale, owner: int, group) -> Replicas:
    """Every rank of ``group`` at once: send this rank's replicated experts (it owns experts ``[32 * owner, 32 * owner
    + 32)``) to the ranks that also hold them, and return the replicas it receives. The group's ranks own the blocks
    their offsets name; ``group`` ranks ``r`` and owners are matched by an all_gather of ``owner``."""
    owners = [None] * dist.get_world_size(group)
    dist.all_gather_object(owners, owner, group=group)
    peer = {o: dist.get_global_rank(group, r) for r, o in enumerate(owners)}
    mine = _per_expert(w, norm_scale)
    held = b.replicas(owner)
    out = [torch.empty((len(held), *t.shape[1:]), dtype=t.dtype, device=t.device) for t in mine]
    ops = []
    for q in range(b.RANKS):
        if q == owner:
            continue
        sent = [j for j in range(b.LOCAL) if b.second_holder(b.LOCAL * owner + j) == q]
        got = [i for i, e in enumerate(held) if e // b.LOCAL == q]  # contiguous: held is in id order
        for t, o in zip(mine, out, strict=True):
            ops.append(dist.P2POp(dist.isend, t[sent].contiguous(), peer[q], group))
            ops.append(dist.P2POp(dist.irecv, o[got[0] : got[-1] + 1], peer[q], group))
    for req in dist.batch_isend_irecv(ops):
        req.wait()
    w1, s1, w2, s2, norm = out
    return Replicas(owner, w1, s1.flatten(0, 1), w2, s2.flatten(0, 1), torch.cat((norm_scale, norm)))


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
    if every rank of the EP group is ready."""
    from vllm.distributed import get_ep_group

    akr = original(_prepare)(cls, moe, experts, reason)
    group = get_ep_group()
    ready = (
        akr is not None
        and group.world_size == b.RANKS
        and akr.weights.w1.shape[0] == b.LOCAL
        and akr.offset == b.LOCAL * dist.get_rank()  # the balanced op's rank: its default-group rank
    )
    if agree(ready, group.cpu_group):
        _REPLICAS[akr.weights.w1.data_ptr()] = exchange(
            akr.weights, akr.norm_scale, akr.offset // b.LOCAL, group.device_group
        )
    return akr

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts spread over EP8 by replicas: a layer's replica table, which rank also holds which of another
rank's experts, and each step's assignment of every activated expert to one of its holders.

A rank owns experts ``[32 * rank, 32 * rank + 32)`` (vLLM's contiguous expert map) and also holds ``n`` of the other
ranks' experts, as the layer's replica table ``rep_ids`` (``RANKS * n`` expert ids, distinct) names them: entries
``[n * r, n * r + n)`` are rank ``r``'s replicas, in its replica slots' order (slot ``32 + i`` holds entry ``n * r +
i``). The ids are distinct, so an expert has at most one holder besides its owner; an entry naming an expert of the
rank's own block names no second holder (its slot is unused). A step's routes are the same on every rank (the router
runs on the same rows everywhere), and the assignment reads nothing else: every rank computes the same one, and each
route is computed by exactly one rank. Decode time is the weight read, so the load is a rank's count of experts: the
experts with one holder go to it, then the others in id order, each to its holder with the fewer experts so far (ties
to the lower rank). A kernel runs it in one pass."""

import torch

RANKS = 8
LOCAL = 32  # experts a rank owns
EXPERTS = RANKS * LOCAL


def second_holders(rep_ids) -> list[int]:
    """Every expert's holder besides its owner under the replica table ``rep_ids``, -1 where its owner alone holds it."""
    n = len(rep_ids) // RANKS
    held = [-1] * EXPERTS
    for i, e in enumerate(int(e) for e in rep_ids):
        if e // LOCAL != i // n:
            held[e] = i // n
    return held


def assign(topk_ids: torch.Tensor, rep_ids) -> torch.Tensor:
    """``[EXPERTS]`` int32: the rank that computes each expert's routes this step, -1 where no route picks it."""
    routes = torch.bincount(topk_ids.flatten().long(), minlength=EXPERTS).tolist()
    second = second_holders(rep_ids)
    ranks = [-1] * EXPERTS
    load = [0] * RANKS
    active = [e for e in range(EXPERTS) if routes[e]]
    for e in active:
        if second[e] < 0:
            ranks[e] = e // LOCAL
            load[ranks[e]] += 1
    for e in (e for e in active if second[e] >= 0):
        ranks[e] = min((e // LOCAL, second[e]), key=lambda r: (load[r], r))
        load[ranks[e]] += 1
    return torch.tensor(ranks, dtype=torch.int32)


def local_slots(topk_ids: torch.Tensor, rank: int, rep_ids) -> torch.Tensor:
    """``topk_ids``' shape: each route's slot on ``rank`` (its own experts ``0..31``, its replicas ``32 + i``), -1 for
    the routes another rank computes."""
    n = len(rep_ids) // RANKS
    table = torch.full((EXPERTS,), -1, dtype=torch.int32)
    table[LOCAL * rank : LOCAL * (rank + 1)] = torch.arange(LOCAL, dtype=torch.int32)
    for i, e in enumerate(int(e) for e in rep_ids[n * rank : n * (rank + 1)]):
        if e // LOCAL != rank:
            table[e] = LOCAL + i
    mine = assign(topk_ids, rep_ids) == rank
    slots = table[topk_ids.long()]
    return torch.where(mine[topk_ids.long()], slots, torch.full_like(slots, -1))

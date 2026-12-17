# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Ergo's routed experts spread over EP8 by replicas: a static map of which rank also holds which of another rank's
experts, and each step's assignment of every activated expert to one of its holders.

A rank owns experts ``[32 * rank, 32 * rank + 32)`` (vLLM's contiguous expert map) and also holds 16 of the other
ranks' experts: owner ``o``'s local slots ``j < 16`` are held again by rank ``(o + 1 + j % 7) % 8``, so every rank holds
16 replicas, two or three from each other rank. A step's routes are the same on every rank (the router runs on the
same rows everywhere), and the assignment reads nothing else: every rank computes the same one, and each route is
computed by exactly one rank. Decode time is the weight read, so the load is a rank's count of experts: the experts
with one holder go to it, then the others in id order, each to its holder with the fewer experts so far (ties to the
lower rank). On serving's routes that is as even as taking the most routed first, and a kernel runs it in one pass."""

import torch

RANKS = 8
LOCAL = 32  # experts a rank owns
REPLICATED = 16  # owned slots ``j < REPLICATED`` are held a second time
EXPERTS = RANKS * LOCAL


def second_holder(expert: int) -> int | None:
    """The rank that holds ``expert`` besides its owner, or None."""
    owner, slot = divmod(expert, LOCAL)
    return (owner + 1 + slot % 7) % RANKS if slot < REPLICATED else None


def replicas(rank: int) -> list[int]:
    """The experts ``rank`` holds besides its own, in its replica slots' order (``LOCAL + i``)."""
    return [e for e in range(EXPERTS) if second_holder(e) == rank]


def assign(topk_ids: torch.Tensor) -> torch.Tensor:
    """``[EXPERTS]`` int32: the rank that computes each expert's routes this step, -1 where no route picks it."""
    routes = torch.bincount(topk_ids.flatten().long(), minlength=EXPERTS).tolist()
    ranks = [-1] * EXPERTS
    load = [0] * RANKS
    active = [e for e in range(EXPERTS) if routes[e]]
    for e in active:
        if second_holder(e) is None:
            ranks[e] = e // LOCAL
            load[ranks[e]] += 1
    for e in (e for e in active if second_holder(e) is not None):
        owner, other = e // LOCAL, second_holder(e)
        ranks[e] = min((owner, other), key=lambda r: (load[r], r))
        load[ranks[e]] += 1
    return torch.tensor(ranks, dtype=torch.int32)


def local_slots(topk_ids: torch.Tensor, rank: int) -> torch.Tensor:
    """``topk_ids``' shape: each route's slot on ``rank`` (its own experts ``0..31``, its replicas ``32..47``), -1 for
    the routes another rank computes."""
    table = torch.full((EXPERTS,), -1, dtype=torch.int32)
    table[LOCAL * rank : LOCAL * (rank + 1)] = torch.arange(LOCAL, dtype=torch.int32)
    for i, e in enumerate(replicas(rank)):
        table[e] = LOCAL + i
    mine = assign(topk_ids) == rank
    slots = table[topk_ids.long()]
    return torch.where(mine[topk_ids.long()], slots, torch.full_like(slots, -1))

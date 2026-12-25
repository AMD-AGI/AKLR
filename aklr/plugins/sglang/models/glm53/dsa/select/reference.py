# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
from typing import Any

import torch

from aklr.core.operator import Correctness, Reference
from aklr.core.operator.criteria import EqualCriterion
from aklr.plugins.sglang.models.glm53.dsa.layout import PAGE, TOPK, index_keys

SCORES_AT_ONCE = 2**28  # 1 GB
LISTS_AT_ONCE = 512  # rows whose lists are scored together: 1 GB of keys


class Glm53DsaSelectPrefillReference(Reference):
    """Each row's keys scored in fp32 and the 2048 highest taken; their slots in the order of the context."""

    criteria = {"topk_indices": {torch.int32: EqualCriterion()}}  # by check's rule

    def run(
        self,
        index_query: torch.Tensor,
        index_gates: torch.Tensor,
        index_k_cache: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        row_to_request: torch.Tensor,
    ) -> torch.Tensor:
        lists = torch.full((len(seq_lens), TOPK), -1, dtype=torch.int32)
        for request in row_to_request.unique().tolist():
            rows = (row_to_request == request).nonzero()[:, 0]
            tokens = torch.arange(int(seq_lens[rows].max()))
            slots = page_table[request, tokens // PAGE] * PAGE + tokens % PAGE
            keys = index_keys(index_k_cache, slots)
            for some in rows.split(math.ceil(SCORES_AT_ONCE / len(tokens))):
                scores = _scores(index_query[some], index_gates[some], keys)
                seen = seq_lens[some, None]
                scores.masked_fill_(tokens >= seen, -torch.inf)
                best = scores.topk(min(TOPK, len(tokens))).indices.sort().values
                # a row that sees fewer tokens has them first, in their order
                lists[some, : best.shape[1]] = slots[best].where(best < seen, -1).int()
        return lists

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """By _wrong_lists. The metric is the number of rows that are wrong."""
        lists, right = actual["topk_indices"], expected["topk_indices"]
        if (lists.shape, lists.dtype) != (right.shape, right.dtype):
            return super().check(actual, expected)
        rows = _wrong_lists(lists, right, expected).nonzero().flatten().tolist()
        failures = {"topk_indices": f"{len(rows)} rows of {len(lists)}, such as {rows[:4]}"} if rows else {}
        return Correctness(metrics={"topk_indices": len(rows)}, failures=failures)


class Glm53DsaSelectVerifyReference(Glm53DsaSelectPrefillReference):
    """As Glm53DsaSelectPrefillReference: a verify step's requests have rows_per_request rows each."""

    def run(self, **inputs: Any) -> torch.Tensor:  # type: ignore[override]  # the inputs of another operator
        return super().run(**_as_prefill(inputs))

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        return super().check(actual, _as_prefill(expected))


def _as_prefill(inputs: dict[str, Any]) -> dict[str, Any]:
    """A verify step's inputs as a prefill has them: a page table a request, and each row's request."""
    inputs = dict(inputs)
    step = inputs.pop("rows_per_request")
    inputs["page_table"] = inputs["page_table"][::step]
    inputs["row_to_request"] = torch.arange(len(inputs["seq_lens"])) // step
    return inputs


def _scores(query: torch.Tensor, gates: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """The scores [rows, n] of the keys [n, 128], or of each row's own [rows, n, 128]: the sum over the heads
    of gate * relu(query . key).
    """
    scores = torch.zeros(len(query), keys.shape[-2])
    for head in range(query.shape[1]):
        q = query[:, head, :, None].float()
        products = (keys @ q)[..., 0] if keys.dim() == 3 else q[..., 0] @ keys.T
        scores += products.relu_().mul_(gates[:, head, None])
    return scores


def _wrong_lists(lists: torch.Tensor, right: torch.Tensor, inputs: dict[str, Any]) -> torch.Tensor:
    """Which rows' lists are wrong [rows], against the reference's.

    A list may be in any order. It is right when it has as many slots as the reference's, then -1; when they
    are all of the row's context, each once; and when none of them scores lower than a slot it leaves out, by
    more than the margins of the two scores. A margin is what an fp32 sum of the score's products may be off
    by, the kernel's and this one's: (128 + heads) ulps each of the sum over the heads of |gate| |query|
    |key|.
    """
    ordered, right_ordered = lists.sort(dim=1).values, right.sort(dim=1).values
    wrong = ((lists >= 0) != (right >= 0)).any(1)
    wrong |= ((ordered[:, 1:] == ordered[:, :-1]) & (ordered[:, 1:] >= 0)).any(1)
    extra, left_out = _not_in(lists, right_ordered), _not_in(right, ordered)
    positions = _positions(lists, inputs)
    wrong |= (extra & ((positions < 0) | (positions >= inputs["seq_lens"][:, None]))).any(1)
    query, gates, cache = (inputs[name] for name in ("index_query", "index_gates", "index_k_cache"))
    for rows in (extra.any(1) & ~wrong).nonzero().flatten().split(LISTS_AT_ONCE):
        size = (gates[rows].abs() * query[rows].float().norm(dim=-1)).sum(1, keepdim=True)
        margin = 2 * sum(query.shape[1:]) * 2**-24 * size
        bounds = []
        for slots, sign in ((lists[rows], 1), (right[rows], -1)):
            keys = index_keys(cache, slots.clamp(min=0))
            bounds.append(_scores(query[rows], gates[rows], keys) + sign * margin * keys.norm(dim=-1))
        lowest_taken = bounds[0].masked_fill(~extra[rows], torch.inf).amin(1)
        highest_left_out = bounds[1].masked_fill(~left_out[rows], -torch.inf).amax(1)
        wrong[rows] = lowest_taken < highest_left_out
    return wrong


def _not_in(slots: torch.Tensor, ordered: torch.Tensor) -> torch.Tensor:
    """Which slots, -1 aside, are not in their row of ordered."""
    at = torch.searchsorted(ordered.contiguous(), slots.contiguous()).clamp(max=ordered.shape[1] - 1)
    return (slots >= 0) & (ordered.gather(1, at) != slots)


def _positions(slots: torch.Tensor, inputs: dict[str, Any]) -> torch.Tensor:
    """The position of each slot in its row's context, -1 where the context does not have it."""
    page_table, lens, requests = inputs["page_table"], inputs["seq_lens"], inputs["row_to_request"].long()
    longest = torch.zeros(len(page_table), dtype=lens.dtype).scatter_reduce_(0, requests, lens, "amax")
    request, place = (torch.arange(page_table.shape[1]) * PAGE < longest[:, None]).nonzero(as_tuple=True)
    pool = len(inputs["index_k_cache"])
    held = (request * pool + page_table[request, place]).sort()  # a page by its request too
    pages = slots.long() // PAGE
    wanted = requests[:, None] * pool + pages
    at = torch.searchsorted(held.values, wanted).clamp(max=len(held.values) - 1)
    there = (pages >= 0) & (pages < pool) & (held.values[at] == wanted)
    return torch.where(there, place[held.indices[at]] * PAGE + slots % PAGE, -1)

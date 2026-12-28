# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from dataclasses import dataclass
from typing import Any

import torch

from aklr.core.operator import Reference, SNRCriterion
from aklr.core.operator.criteria import EqualCriterion
from aklr.core.operator.reference import Correctness

BLOCK = 128  # tokens of a block
KEPT = 16  # blocks a row attends to
PAGES = 16  # pages of a cache block, 8 of keys and 8 of values


@dataclass(frozen=True, kw_only=True)
class WorstRowSNRCriterion(SNRCriterion):
    """The SNR of the row furthest off: over all the rows, one wrong row of many would pass."""

    def measure(self, actual: torch.Tensor, expected: torch.Tensor) -> float:
        measure = super().measure
        rows = [measure(*pair) for pair in zip(actual, expected, strict=True)]
        return torch.tensor(rows).min().item()  # NaN if any is


class MiniMaxM3SparseDecodeReference(Reference):
    """The attention a row at a time in float32, the caches' values taken as they are."""

    criteria = {
        # aiter's attention rounds its queries and its probabilities to fp8: a row is 26 dB or more here
        "out": {torch.bfloat16: WorstRowSNRCriterion(min_db=20)},
        # of the kernel's own order and of ties: check says which blocks are right
        "topk_ids": {torch.int32: EqualCriterion()},
    }

    def run(
        self,
        q: torch.Tensor,
        index_q: torch.Tensor,
        index_k_cache: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        k_scale: torch.Tensor,
        v_scale: torch.Tensor,
        query_len: int,
        sm_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        kept = torch.full((q.shape[0], KEPT), -1, dtype=torch.int32, device=q.device)
        for row in range(q.shape[0]):
            request, position = _place(row, seq_lens, query_len)
            if position >= 0:
                scores, _ = _scores(index_q[row], index_k_cache, index_block_table[request], position)
                own = position // BLOCK
                best = scores.sort(dim=0, descending=True, stable=True).indices[: KEPT - 1]
                kept[row, 0] = own
                kept[row, 1 : 1 + len(best)] = best.int()
        out = _attend(q, k_cache, v_cache, block_table, seq_lens, k_scale, v_scale, query_len, sm_scale, kept)
        return out, kept

    def check(self, actual: dict[str, Any], expected: dict[str, Any]) -> Correctness:
        """The blocks may be in any order after the row's own, and others where float32 sums cannot tell their
        scores apart; out is judged against the attention to the kernel's own blocks.
        """
        ids, right = actual["topk_ids"], expected["topk_ids"]
        if (ids.shape, ids.dtype) == (right.shape, right.dtype):
            call = {name: expected[name] for name in ("index_q", "index_k_cache", "index_block_table")}
            wrong = _wrong_rows(ids, right, call, expected["seq_lens"], expected["query_len"])
            if not wrong:
                attended = _attend(
                    expected["q"],
                    expected["k_cache"],
                    expected["v_cache"],
                    expected["block_table"],
                    expected["seq_lens"],
                    expected["k_scale"],
                    expected["v_scale"],
                    expected["query_len"],
                    expected["sm_scale"],
                    ids,
                )
                expected = expected | {"topk_ids": ids, "out": attended}
        return super().check(actual, expected)


def _place(row: int, seq_lens: torch.Tensor, query_len: int) -> tuple[int, int]:
    """A row's request and position."""
    request = row // query_len
    return request, int(seq_lens[request]) - query_len + row % query_len


def _scores(
    query: torch.Tensor, cache: torch.Tensor, table: torch.Tensor, position: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The scores of the blocks before the row's own, and how far off a float32 sum may have each."""
    keys = _picked(cache, table[: position // BLOCK])
    query = query.float()
    error = 2 * (len(query) + 1) * 2.0**-24 * query.norm() * keys.norm(dim=-1).amax(-1)
    return (keys @ query).amax(-1), error


def _attend(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    query_len: int,
    sm_scale: float,
    kept: torch.Tensor,
) -> torch.Tensor:
    """Each row's attention to the tokens of its blocks kept, up to its own position."""
    out = torch.zeros_like(q)
    page = torch.arange(PAGES // 2, device=q.device)
    for row in range(q.shape[0]):
        request, position = _place(row, seq_lens, query_len)
        if position < 0:
            continue
        blocks = kept[row][kept[row] >= 0].long()
        pages = (block_table[request, blocks].long()[:, None] * PAGES + page).flatten()
        keys = _picked(k_cache, pages)[:, 0].transpose(1, 2).flatten(2).flatten(0, 1)
        values = _picked(v_cache, pages)[:, 0, 0].transpose(1, 2).flatten(0, 1)
        token = (blocks[:, None] * BLOCK + torch.arange(BLOCK, device=q.device)).flatten()
        logits = (q[row].float() @ keys.T * k_scale * sm_scale).masked_fill(token > position, -torch.inf)
        out[row] = (logits.softmax(-1) @ values * v_scale).to(q.dtype)
    return out


def _picked(cache: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """cache[index] in float32, by its bytes: torch indexes no fp8 tensor on a GPU."""
    return cache.view(torch.uint8)[index.long()].view(cache.dtype).float()


def _wrong_rows(
    ids: torch.Tensor, right: torch.Tensor, call: dict[str, Any], seq_lens: torch.Tensor, query_len: int
) -> list[int]:
    """The rows whose blocks are not right ones."""
    differ = (ids[:, 0] != right[:, 0]) | ((ids < 0) != (right < 0)).any(-1)
    wrong = differ.nonzero().flatten().tolist()
    others = ~differ & (ids.sort(-1).values != right.sort(-1).values).any(-1)
    for row in others.nonzero().flatten().tolist():
        request, position = _place(row, seq_lens, query_len)
        scores, error = _scores(
            call["index_q"][row], call["index_k_cache"], call["index_block_table"][request], position
        )
        mine, best = set(ids[row, 1:].tolist()) - {-1}, set(right[row, 1:].tolist()) - {-1}
        if len(mine) != len(best) or not all(0 <= block < len(scores) for block in mine):
            wrong.append(row)
            continue
        extra, missing = list(mine - best), list(best - mine)
        if (scores[extra] + error[extra]).min() < (scores[missing] - error[missing]).max():
            wrong.append(row)
    return wrong

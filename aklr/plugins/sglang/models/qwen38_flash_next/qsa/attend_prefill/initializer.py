# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, TensorValue, Workload

BLOCK = 4  # tokens the indexer selects together
BLOCK_TOPK = 512
PAGE = 64  # tokens the KV pool hands out together
TILE = 16  # the rows, and the bytes, of a tile of aiter's shuffle_weight
SCORES_AT_ONCE = 2**28


class Qwen38QsaAttendPrefillInitializer(Initializer):
    """The inputs of a prefill's batches, a group a batch of the workload's traces. A trace's first line says
    what it is of, each after it is a batch: each request's [q, kv], its new tokens and all it has with them.

        {"model": "amd/...", "steps": "...", "pool": 4000000, "noise": 0.6, "kept": 0.7,
         "scores": [[5, 2.5], [600, 2.5]]}
        [[1530, 90412]]

    A third number of a request is the tokens each of its rows is to see, whichever its place: 1 in the batch
    sglang captures its prefill graphs with, whose tokens are all at position 0.

    Where the workload has a token_slot_table, k and v are a pool of the trace's many tokens, in which each
    request has pages of its own in random order; else the batch's own. Gates and values are N(0, 1). A row's
    scores, scaling * q @ k, are normal with the mean and the spread of one of the pairs in scores, which the
    batches take in turn: 5 +- 2.5 is about what the target's layers have, 600 +- 2.5 the higher ones of the
    draft's layer.

    A row's blocks are those of the highest sum of a score of the block, N(0, 1) and the same for all rows of
    the request, and a row's own, N(0, noise) and correlated by kept with the row before's. So rows share
    blocks, neighbours most, as the selections the model makes do: of 25000 blocks, with 0.6 and 0.7, a row
    has 0.6 of the row before's, and 4 rows have 2 times as many as one, 16 rows 4 times.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
            elif isinstance(value, TensorValue):
                fixed[name] = value.dtype
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        heads, kv_heads, dim = fixed["heads"], fixed["kv_heads"], fixed["dim"]
        layer = _fp8_linear(fixed["hidden"], heads * dim, generator)
        groups, pools = [], {}
        for trace in workload.traces:
            settings, *batches = map(json.loads, (Path(__file__).parent / trace).read_text().splitlines())
            scores = settings["scores"]
            for number, batch in enumerate(batches):
                new, lengths = ([request[i] for request in batch] for i in range(2))
                rows, kv_rows, table = sum(new), sum(new), None
                if fixed["token_slot_table"] is not None:
                    kv_rows = settings["pool"]
                    table = _slot_table(lengths, kv_rows, generator)
                mean, spread = scores[number % len(scores)]
                # q @ k's mean is of their parts along (1, 1, ..), its spread of those across
                along = (mean / (dim * fixed["scaling"])) ** 0.5
                if (kv_rows, mean) not in pools:
                    k, v = torch.randn(2, kv_rows, kv_heads, dim, generator=generator)
                    k = k - k.mean(-1, keepdim=True) + along
                    pools[kv_rows, mean] = k.to(fixed["k"]), v.to(fixed["v"])
                k, v = pools[kv_rows, mean]
                q, gate = torch.randn(2, rows, heads, dim, generator=generator)
                q = (q - q.mean(-1, keepdim=True)) * spread / (dim**0.5 * fixed["scaling"]) + along
                groups.append(
                    {
                        "q": q.to(torch.bfloat16),
                        "gate": gate.to(torch.bfloat16),
                        "k": k,
                        "v": v,
                        "topk_indices": torch.cat(
                            [
                                _selected(q_rows, kv, settings["noise"], settings["kept"], generator, *seen)
                                for q_rows, kv, *seen in batch
                            ]
                        ),
                        "cu_seqlens_q": torch.tensor([0, *new]).cumsum(0).int(),
                        "seq_lens": torch.tensor(lengths).int(),
                        "token_slot_table": table,
                        **layer,
                        "scaling": fixed["scaling"],
                        "max_extend_len": max(new),
                        "max_seq_len": max(lengths),
                        "total_seq_len": sum(lengths),
                    }
                )
        return groups


def _slot_table(lengths: list[int], pool: int, generator: torch.Generator) -> torch.Tensor:
    """A row a request, its tokens' rows in the pool, 0 past its last."""
    pages = torch.randperm(pool // PAGE, generator=generator)
    longest = max(lengths)
    table = torch.zeros(len(lengths), longest, dtype=torch.int32)
    position = torch.arange(longest)
    for row, length in enumerate(lengths):
        its, pages = pages.split([-(-length // PAGE), len(pages) - -(-length // PAGE)])
        table[row, :length] = (its[position // PAGE % len(its)] * PAGE + position % PAGE)[:length]
    return table


def _fp8_linear(hidden: int, width: int, generator: torch.Generator) -> dict[str, torch.Tensor]:
    """An FP8 weight with a scale a row, whose largest magnitude is at 448, as Quark quantizes."""
    weight = torch.randn(hidden, width, generator=generator) * width**-0.5
    scale = weight.abs().amax(1, keepdim=True) / 448
    codes = (weight / scale).to(torch.float8_e4m3fn)
    tiles = codes.reshape(hidden // TILE, TILE, width // TILE, TILE).transpose(1, 2)
    return {"o_proj_weight": tiles.reshape(hidden, width).contiguous(), "o_proj_weight_scale": scale}


def _selected(
    new: int, length: int, noise: float, kept: float, generator: torch.Generator, sees: int | None = None
) -> torch.Tensor:
    """The lists [new, BLOCK_TOPK * BLOCK + BLOCK - 1] of a request's last new rows of length."""
    blocks = max(length // BLOCK, 1)
    shared, own = torch.randn(2, blocks, generator=generator)
    lists = []
    counts = torch.arange(length - new + 1, length + 1) if sees is None else torch.full((new,), sees)
    for seen in counts.split(max(1, SCORES_AT_ONCE // blocks)):
        scores = torch.randn(len(seen), blocks, generator=generator)
        for row in scores:
            own = row.mul_((1 - kept**2) ** 0.5).add_(own, alpha=kept)
        own = own.clone()
        scores.mul_(noise).add_(shared)
        scores[torch.arange(blocks) >= seen[:, None] // BLOCK] = -torch.inf
        highest, chosen = scores.topk(min(BLOCK_TOPK, blocks), dim=1)
        chosen = chosen.where(highest > -torch.inf, blocks).sort(dim=1).values  # blocks: none
        tokens = (chosen[:, :, None] * BLOCK + torch.arange(BLOCK)).flatten(1)
        taken = (seen // BLOCK).clamp(max=BLOCK_TOPK)[:, None] * BLOCK
        column = torch.arange(BLOCK_TOPK * BLOCK + BLOCK - 1)
        tokens = torch.nn.functional.pad(tokens, (0, len(column) - tokens.shape[1]))
        after = seen[:, None] // BLOCK * BLOCK + column - taken  # the tokens after the last whole block
        after = after.where(after < seen[:, None], -1)
        lists.append(torch.where(column < taken, tokens, after).int())
    return torch.cat(lists)

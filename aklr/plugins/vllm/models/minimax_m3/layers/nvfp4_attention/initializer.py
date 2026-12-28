# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from abc import abstractmethod
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

BLOCK = 128  # tokens of a block
D = 128  # columns of a head
KEPT = 16  # blocks a row attends to
CODES = BLOCK * D // 2  # bytes of a head's codes in a block


class _Nvfp4Initializer(Initializer):
    """One group of inputs a step of the workload's traces. A trace's first line says where the steps are
    from, then a line is a step: each request's [query rows, tokens], as aiter/mla's.

        {"model": "amd/MiniMax-M3.1-Flash-Quark-MXFP4", ...}
        [[8, 8208], [8, 8336]]

    The caches hold the requests' blocks and no others, in a random order, no block two requests'. Their codes
    are drawn evenly, their scales from 0.25 to 1, the queries from N(0, 1).
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("how long the requests of a step are is in a trace")
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        scalars = {name: v.value for name, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for trace in workload.traces:
            for line in (Path(__file__).parent / trace).read_text().splitlines()[1:]:
                step = json.loads(line)
                if len(step) != sizes["b"] or any(rows != scalars["query_len"] for rows, _ in step):
                    raise ValueError(f"{trace} has a step of other requests than the workload's")
                made = self._step([length for _, length in step], sizes, scalars, generator) | scalars
                groups.append({name: made[name] for name in self.definition.inputs})
        return groups

    @abstractmethod
    def _step(
        self, lengths: list[int], sizes: dict[str, int], scalars: dict[str, Any], generator: torch.Generator
    ) -> dict[str, Any]:
        """The tensors of a step of requests this long."""


class MiniMaxM3Nvfp4IndexTopkInitializer(_Nvfp4Initializer):
    """The index's queries, and its cache."""

    def _step(
        self, lengths: list[int], sizes: dict[str, int], scalars: dict[str, Any], generator: torch.Generator
    ) -> dict[str, Any]:
        table = _block_table(lengths, sizes["max_blocks"], generator)
        queries = torch.randn(sizes["m"], sizes["index_heads"], D, generator=generator)
        return {
            "index_q": queries.to(torch.float8_e4m3fn),
            "index_cache": _blocks(_held(lengths), 1, generator).view(-1, BLOCK, 72),
            "index_block_table": table,
            "seq_lens": torch.tensor(lengths, dtype=torch.int32),
        }


class MiniMaxM3Nvfp4IndexTopkCpInitializer(MiniMaxM3Nvfp4IndexTopkInitializer):
    """The queries each rank's own, the rest the same on every rank."""

    def _step(
        self, lengths: list[int], sizes: dict[str, int], scalars: dict[str, Any], generator: torch.Generator
    ) -> dict[str, Any]:
        made = super()._step(lengths, sizes, scalars, generator)
        ranks = [
            torch.randn(made["index_q"].shape, generator=generator) for _ in range(dist.get_world_size())
        ]
        return made | {"index_q": ranks[dist.get_rank()].to(torch.float8_e4m3fn)}


class MiniMaxM3Nvfp4AttentionFrontInitializer(_Nvfp4Initializer):
    """The projection's rows, N(0, 1), each at its request's next position and slots, the norms' weights
    N(0, 0.01) and a rotary cache of theta 1e4.
    """

    def _step(
        self, lengths: list[int], sizes: dict[str, int], scalars: dict[str, Any], generator: torch.Generator
    ) -> dict[str, Any]:
        seq_lens = torch.tensor(lengths, dtype=torch.int32)
        tables = [_block_table(lengths, sizes["max_blocks"], generator) for _ in range(2)]
        query_len = scalars["query_len"]
        positions = (seq_lens.long()[:, None] - query_len + torch.arange(query_len)).flatten()
        request = torch.arange(len(lengths)).repeat_interleave(query_len)
        slots, index_slots = (
            table[request, positions // BLOCK].long() * BLOCK + positions % BLOCK for table in tables
        )
        rotary = sizes["rotary"]
        angles = torch.outer(
            torch.arange(sizes["max_blocks"] * BLOCK).float(), 1e4 ** (-torch.arange(0, rotary, 2) / rotary)
        )
        weights = {
            f"{name}_norm_weight": (0.1 * torch.randn(D, generator=generator)).to(torch.bfloat16)
            for name in ("q", "k", "index_q", "index_k")
        }
        kv_heads = sizes["sides"] // 2
        return weights | {
            "qkv": torch.randn(sizes["m"], sizes["qkv"], generator=generator).to(torch.bfloat16),
            "positions": positions,
            "slot_mapping": slots,
            "index_slot_mapping": index_slots,
            "index_block_table": tables[1],
            "seq_lens": seq_lens,
            "cos_sin_cache": torch.cat([angles.cos(), angles.sin()], dim=-1).to(torch.bfloat16),
            "kv_cache": _kv_cache(_held(lengths), kv_heads, generator),
            "index_cache": _blocks(_held(lengths), 1, generator).view(-1, BLOCK, 72),
            "k_scale": torch.ones(1),
            "v_scale": torch.ones(1),
        }


class MiniMaxM3Nvfp4SparseDecodeInitializer(_Nvfp4Initializer):
    """The queries, the cache, and blocks for each row: its own, then the most it has of 24 its request's rows
    draw from, as rows next to each other pick mostly the same.
    """

    def _step(
        self, lengths: list[int], sizes: dict[str, int], scalars: dict[str, Any], generator: torch.Generator
    ) -> dict[str, Any]:
        query_len, kv_heads = scalars["query_len"], sizes["kv_heads"]
        topk_ids = torch.full((kv_heads, sizes["m"], KEPT), -1, dtype=torch.int32)
        for request, length in enumerate(lengths):
            shared = torch.randperm(max((length - query_len) // BLOCK, 0), generator=generator)[:24]
            for row in range(query_len):
                position = length - query_len + row
                if position < 0:
                    continue
                for head in range(kv_heads):
                    drawn = shared[torch.randperm(len(shared), generator=generator)[: KEPT - 1]]
                    picked = topk_ids[head, request * query_len + row]
                    picked[0] = position // BLOCK
                    picked[1 : 1 + len(drawn)] = drawn.int()
        return {
            "q": torch.randn(sizes["m"], sizes["heads"], D, generator=generator).to(torch.bfloat16),
            "topk_ids": topk_ids,
            "kv_cache": _kv_cache(_held(lengths), kv_heads, generator),
            "block_table": _block_table(lengths, sizes["max_blocks"], generator),
            "seq_lens": torch.tensor(lengths, dtype=torch.int32),
            "k_scale": torch.ones(1),
            "v_scale": torch.ones(1),
        }


def _held(lengths: list[int]) -> int:
    return sum(-(-length // BLOCK) for length in lengths)


def _block_table(lengths: list[int], max_blocks: int, generator: torch.Generator) -> torch.Tensor:
    table = torch.zeros((len(lengths), max_blocks), dtype=torch.int32)
    order = torch.randperm(_held(lengths), generator=generator).int()
    for row, blocks in zip(table, order.split([-(-length // BLOCK) for length in lengths]), strict=True):
        row[: len(blocks)] = blocks
    return table


def _kv_cache(blocks: int, kv_heads: int, generator: torch.Generator) -> torch.Tensor:
    sides = [_blocks(blocks, kv_heads, generator) for _ in range(2)]
    return torch.cat(sides, dim=1).view(blocks, 2 * kv_heads, BLOCK, 72)


def _blocks(blocks: int, heads: int, generator: torch.Generator) -> torch.Tensor:
    """The bytes of blocks, every head's codes and then every head's scales."""
    codes = torch.randint(256, (blocks, heads * CODES), generator=generator, dtype=torch.uint8)
    scales = torch.randint(0x28, 0x38, (blocks, heads * BLOCK * 8), generator=generator, dtype=torch.uint8)
    return torch.cat([codes, scales], dim=1)

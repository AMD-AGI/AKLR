# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload
from aklr.plugins.sglang.monokernels.deepseek_v41_flash.engram.reference import (
    BF16,
    FP8,
    FP8_MAX,
    MX_GROUP,
    TILE,
)

# entries of a hash column's part of the table: 16 million in the model. So many that a rank's bytes, 256 an
# entry, pass 4 GB, where an offset no longer fits in 32 bits
COLUMN_ENTRIES = 3_000_000
ENGRAM_LAYERS = 2  # whose hash_ids sglang keeps side by side
IMAGE_TOKEN = 129264
# about the checkpoint's: the root mean square of an entry's values, and the length of wkv's rows, by output
ENTRY_SIZE = 0.87
KEY_ROWS = (0.36, 0.60, 0.034, 0.053)
VALUE_ROWS = 1.5
# the size of q and k: 0.1 in the checkpoint, where random keys would leave each gate at 1/2
GATE_WEIGHT = 0.6


class DeepseekV41EngramInitializer(Initializer):
    """A group for each point of the workload's traces, files beside this one such as
    [{"rows": 1}, {"rows": 6}]. Every other group has an image's row. The same on every rank, drawn from the
    seed alone, but for its part of the MoE's output and its rows of the table. The weights and the table are
    the same in every group.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        n = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        shuffled = workload.inputs.get("shuffled")
        is_shuffled = isinstance(shuffled, ScalarValue) and bool(shuffled.value)
        rank, ranks = dist.get_rank(), dist.get_world_size()
        shared = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        own = torch.Generator(device=torch.get_default_device()).manual_seed(seed + 1 + rank)

        columns = [
            _in_fp8(ENTRY_SIZE * torch.randn(COLUMN_ENTRIES, n["entry_cols"], generator=own), 1)
            for _ in range(n["hash_cols"] // ranks)
        ]
        rows_of = torch.tensor((*KEY_ROWS, VALUE_ROWS)).repeat_interleave(n["hidden"])
        weight = torch.randn(n["kv_cols"], n["looked_up"], generator=shared) * n["looked_up"] ** -0.5
        wkv, exponents = _in_fp8(weight * rows_of[:, None], MX_GROUP)
        gate = GATE_WEIGHT * torch.randn(2, n["streams"], n["hidden"], generator=shared)
        weights = {
            "table_weight": torch.cat([values for values, _ in columns]),
            "table_codes": (torch.cat([exponents for _, exponents in columns]) + 127).to(torch.uint8),
            "row_start": rank * len(columns) * COLUMN_ENTRIES,
            "wkv_weight": _tiles(wkv) if is_shuffled else wkv,
            "wkv_codes": (exponents + 127).to(torch.uint8),
            "q_weight": gate[0].to(BF16),
            "k_weight": gate[1].to(BF16),
            "shuffled": is_shuffled,
            "image_token_id": IMAGE_TOKEN,
        }
        groups = []
        for index, rows in enumerate(_rows(workload)):
            group = weights | self._step(rows, index % 2 == 1, n, shared, own)
            groups.append({name: group[name] for name in self.definition.inputs})
        return groups

    def _step(
        self, rows: int, with_image: bool, n: dict[str, int], shared: torch.Generator, own: torch.Generator
    ) -> dict[str, torch.Tensor]:
        """What a step of rows gives Engram."""
        streams, hidden, hash_cols = n["streams"], n["hidden"], n["hash_cols"]
        sizes = torch.exp2(2 * torch.rand(rows, streams, 1, generator=shared) - 1)
        comb = (5.6 * torch.eye(streams) + 0.6 * torch.randn(rows, streams, streams, generator=shared)).exp()
        for _ in range(20):  # Sinkhorn's rounds: rows and columns that sum to 1
            comb = comb / comb.sum(2, keepdim=True)
            comb = comb / comb.sum(1, keepdim=True)
        ids = torch.randint(COLUMN_ENTRIES, (rows, ENGRAM_LAYERS, hash_cols), generator=shared)
        tokens = torch.randint(IMAGE_TOKEN, (rows,), generator=shared)
        if with_image:
            tokens[rows // 2] = IMAGE_TOKEN
        return {
            "mlp_out": (0.25 * torch.randn(rows, hidden, generator=own)).to(BF16),
            "residual": (sizes * torch.randn(rows, streams, hidden, generator=shared)).to(BF16),
            "post": 2 * torch.randn(rows, streams, generator=shared).sigmoid(),
            "comb": comb,
            "hash_ids": (ids + COLUMN_ENTRIES * torch.arange(hash_cols))[:, ENGRAM_LAYERS - 1],
            "input_ids": tokens,
        }


def _in_fp8(values: torch.Tensor, block_rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(values [rows, cols] in fp8, the exponent of each block of block_rows by 32: of the least power of two
    that holds it).
    """
    blocks = values.view(len(values) // block_rows, block_rows, -1, MX_GROUP)
    exponents = torch.ceil(torch.log2(blocks.abs().amax((1, 3)) / FP8_MAX))
    return (blocks / torch.exp2(exponents)[:, None, :, None]).to(FP8).view_as(values), exponents


def _tiles(weight: torch.Tensor) -> torch.Tensor:
    """An fp8 weight as aiter's shuffle_weight leaves it."""
    rows, cols = weight.shape
    return (
        weight.view(rows // TILE, TILE, cols // TILE, TILE).transpose(1, 2).reshape(rows, cols).contiguous()
    )


def _rows(workload: Workload) -> list[int]:
    """The counts of rows of the workload's traces."""
    return [
        point["rows"]
        for trace in workload.traces
        for point in json.loads((Path(__file__).parent / trace).read_text())
    ]

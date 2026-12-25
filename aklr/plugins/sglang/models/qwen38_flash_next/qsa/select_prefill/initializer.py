# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class Qwen38QsaSelectPrefillInitializer(Initializer):
    """The inputs of a prefill's batches, a group a batch of the workload's traces. A trace's first line says
    what it is of, each after it is a batch: each request's [q, kv], its new tokens and all it has with them.

        {"model": "amd/...", "steps": "...", "passage": 1024, "share": 0.3}
        [[8192, 8192], [8192, 8192]]
        [[1530, 90412]]

    The rows are the requests' new tokens, the keys their complete blocks. Queries and keys are N(0, 1) and
    of the length the indexer's normalization leaves. The keys of a passage, so many blocks one after another,
    have a share of their variance in common: as in real text a row's best blocks lie in some passages, not
    anywhere, which decides how often a running choice of the best has to be renewed.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        ratio = fixed["compress_ratio"]
        groups = []
        for trace in workload.traces:
            settings, *batches = map(json.loads, (Path(__file__).parent / trace).read_text().splitlines())
            for batch in batches:
                new = torch.tensor([q for q, _ in batch])
                lengths = torch.tensor([kv for _, kv in batch])
                first_keys = (lengths // ratio).cumsum(0) - lengths // ratio
                positions = torch.cat([torch.arange(kv - q, kv) for q, kv in batch])
                starts = first_keys.repeat_interleave(new)
                keys = [
                    _keys(blocks, fixed["dim"], settings["passage"], settings["share"], generator)
                    for blocks in (lengths // ratio).tolist()
                ]
                groups.append(
                    {
                        "q": _normalized(
                            torch.randn(len(positions), fixed["heads"], fixed["dim"], generator=generator)
                        ),
                        "compressed_keys": _normalized(torch.cat(keys)),
                        "row_starts": starts.int(),
                        "row_ends": (starts + (positions + 1) // ratio).int(),
                        "query_positions": positions,
                        "sequence_lengths_for_rows": lengths.repeat_interleave(new).int(),
                        "max_row_keys": int(lengths.max()) // ratio,
                        "token_topk": fixed["token_topk"],
                        "compress_ratio": ratio,
                    }
                )
        return groups


def _keys(blocks: int, dim: int, passage: int, share: float, generator: torch.Generator) -> torch.Tensor:
    """The index keys [blocks, 1, dim] of a request, those of a passage alike by share."""
    common = torch.randn(-(-blocks // passage), 1, dim, generator=generator)
    own = torch.randn(blocks, 1, dim, generator=generator)
    return share**0.5 * common.repeat_interleave(passage, 0)[:blocks] + (1 - share) ** 0.5 * own


def _normalized(values: torch.Tensor) -> torch.Tensor:
    return (values / values.square().mean(-1, keepdim=True).sqrt()).to(torch.bfloat16)

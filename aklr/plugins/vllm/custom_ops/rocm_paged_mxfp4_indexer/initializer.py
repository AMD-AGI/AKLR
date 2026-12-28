# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload


class Mxfp4IndexerInitializer(Initializer):
    """Synthetic disjoint shuffled pages, packed queries and scales as in vLLM's _queries.
    Keys are synthetic MXFP4 codes with the same exponent range. The last page is partially filled. A row
    has no more keys than its pages hold and max_model_len allows.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if workload.traces:
            raise ValueError("expected fixed MXFP4 decode geometry")
        sizes = {k: v.size for k, v in workload.axes.items() if isinstance(v, FixedValue)}
        scalars = {k: v.value for k, v in workload.inputs.items() if isinstance(v, ScalarValue)}
        gen = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        rows, heads = sizes["rows"], sizes["heads"]
        pages, entries, cols = sizes["pages"], sizes["entries"], sizes["cols"]
        if pages < rows * cols:
            raise ValueError("each request needs its own pages")

        def packed(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.randint(256, shape, generator=gen, dtype=torch.uint8)

        def scales(shape: tuple[int, ...]) -> torch.Tensor:
            return torch.randint(122, 130, shape, generator=gen, dtype=torch.uint8)

        table = torch.randperm(pages, generator=gen, dtype=torch.int32)[: rows * cols].view(rows, cols)
        most_keys = min(cols * entries, scalars["max_model_len"])
        lengths = torch.randint(1, most_keys + 1, (rows,), generator=gen, dtype=torch.int32)
        lengths[0] = max(1, most_keys - 3)
        if rows > 1:
            lengths[1] = min(17, most_keys)
        cache = torch.cat([packed((pages, entries * 64)), scales((pages, entries * 4))], dim=1)
        pool = sizes.get("pool")
        inputs = {
            "q_values": packed((rows, heads, 64)),
            "q_scale": scales((rows, heads, 4)).view(torch.int32).squeeze(-1),
            "weights": torch.randn(rows, heads, generator=gen, dtype=torch.float32),
            "kv_cache": cache.view(pages, entries, 68),
            "seq_lens": lengths,
            "block_table": table,
            "topk_indices": torch.full((rows, sizes["topk"]), 7, dtype=torch.int32),
            "candidate_blocks": None if pool is None else torch.full((rows, pool), 5, dtype=torch.int32),
            "block_ends": None if pool is None else (lengths + 7) // 8,
        }
        return [inputs | scalars]

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, ScalarValue, Workload

BLOCK_TOKENS = 4  # indexer_compress_ratio


class Qwen38QsaSelectVerifyInitializer(Initializer):
    """Verify steps of the workload's traces, files beside this one such as

        {"server": {"slots": 3827008, "table": 4098, ...},
         "steps": [{"m": 16, "requests": [[4, 70116], [4, 135]]}]}

    server has what a workload leaves open, the sizes the server's memory settings gave its caches: slots, the
    tokens of its KV cache, of which the index's pool has a key each 4; table, the pages of the table of a
    row. A request of a step is [q, kv]: its rows, and the tokens of its context its last row attends, itself
    included; the row before attends one less. m is the rows of the graph the step runs in: the rows past the
    requests' are the padding sglang fills a graph with, a context of 1 token.

    A request's pages are drawn from the pool, no page twice while there are enough; a row's table past its
    context holds any pages, as a table used before does. Page 0 is nobody's, as in sglang's pool, and what
    padded rows have. Queries and keys are N(0, 1), as normalized ones are.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        fixed: dict[str, Any] = {}
        for name, value in (workload.axes | workload.inputs).items():
            if isinstance(value, FixedValue):
                fixed[name] = value.size
            elif isinstance(value, ScalarValue):
                fixed[name] = value.value
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        h, d, page = (fixed[name] for name in ("h", "d", "page"))
        groups = []
        for name in workload.traces:
            trace = json.loads((Path(__file__).parent / name).read_text())
            pages, table = trace["server"]["slots"] // (page * BLOCK_TOKENS), trace["server"]["table"]
            pool = torch.randn(pages, page, 1, d, generator=generator, dtype=torch.bfloat16)
            for step in trace["steps"]:
                m = step["m"]
                tokens = [kv - q + 1 + row for q, kv in step["requests"] for row in range(q)]
                counts = torch.tensor(tokens + [1] * (m - len(tokens)), dtype=torch.int32) // BLOCK_TOKENS
                page_table = torch.zeros(m, table, dtype=torch.int32)
                drawn = torch.randperm(pages - 1, generator=generator) + 1
                first = row = 0
                for q, kv in step["requests"]:
                    own = torch.randint(pages, (table,), generator=generator)
                    used = -(-kv // (page * BLOCK_TOKENS))
                    own[:used] = drawn[(first + torch.arange(used)) % len(drawn)]
                    page_table[row : row + q] = own
                    first, row = first + used, row + q
                groups.append(
                    {
                        "index_query": torch.randn(m, h, d, generator=generator, dtype=torch.bfloat16),
                        "index_keys": pool,
                        "page_table": page_table,
                        "block_counts": counts,
                        "block_topk": fixed["block_topk"],
                    }
                )
        return groups

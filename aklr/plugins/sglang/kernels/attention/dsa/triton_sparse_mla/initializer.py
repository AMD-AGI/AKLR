# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload
from aklr.core.operator.baseline import ROTATING_BUFFER_MB

# the KV cache's sizes: triton compiles a kernel one way for a cache within 2 GB and another past it
CACHES_MB = (ROTATING_BUFFER_MB, 4096)


class SparseMlaFwdInitializer(Initializer):
    """Inputs as sglang makes them, one group per step of the workload's traces. A trace is of a model and its
    traffic, whatever engine serves it: its first line what the model fixes, then a line per step, each
    request's [q, kv], its query rows and the KV its last row sees.

        {"model": "zai-org/GLM-5.3", "topk": 2048}
        [[4, 18]]
        [[4, 58749]]

    A step is one call: a row per query row, row t of a request's q seeing kv - q + 1 + t of its KV, at most
    topk, the entries sparse attention picks. The q rows of a request read the same entries, as the tokens
    MTP has verified in a step do, each the first it sees of them; two requests read none in common. A file
    holds one kind of step, c requests of mtp rows each (traces/glm53.agentx.c2.mtp4.jsonl), and a workload
    names every kind that has its rows. What sglang adds is here, not in the trace: the KV cache, of each
    size in CACHES_MB, or as large as the fullest step's requests need where that is more, every step a
    group of inputs in each; a row's list topk long, -1 past its entries; q_nope and q_rope the two parts of
    one tensor. The workload fixes heads, d_v and d_rope. The queries and the KV cache are N(0, 1); a
    request's entries are drawn from the whole cache.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("how many rows a call has and how long their KV is, is in a trace")
        steps = []  # of every trace: the file, its topk, the step
        for trace in workload.traces:
            lines = (Path(__file__).parent / trace).read_text().splitlines()
            settings, *its_steps = (json.loads(line) for line in lines if line.strip())
            steps += [(trace, settings["topk"], step) for step in its_steps]
        sizes = {name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)}
        if not {"heads", "d_v", "d_rope"} <= sizes.keys():
            raise ValueError("a workload fixes heads, d_v and d_rope: no trace has them")
        heads, d_v, d_qk = sizes["heads"], sizes["d_v"], sizes["d_v"] + sizes["d_rope"]
        scalars: dict[str, Any] = {}
        dtype: dict[str, torch.dtype] = {}
        for name, arg in self.definition.inputs.items():
            written = workload.inputs.get(name)
            if isinstance(arg, Scalar):
                # as the workload has it; not written, the one value it is taken at, or as left out
                unwritten = arg.values[0] if arg.values else arg.default
                scalars[name] = written.value if isinstance(written, ScalarValue) else unwritten
            else:
                # the workload's dtype; not written, its first
                written_dtype = written.dtype if isinstance(written, TensorValue) else None
                dtype[name] = written_dtype or arg.dtypes[0]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        entry_bytes = d_qk * torch.empty(0, dtype=dtype["kv"]).element_size()
        fullest = max(sum(min(kv, topk) for _, kv in step) for _, topk, step in steps)
        groups = []
        for megabytes in CACHES_MB:
            pages = max(fullest, -(-megabytes * 2**20 // entry_bytes))
            cache = torch.empty(pages, 1, d_qk, dtype=dtype["kv"])
            if torch.cuda.is_available():  # compiling ahead, without one, reads no values
                cache.copy_(torch.randn(cache.shape, generator=generator))
            for trace, topk, step in steps:
                if min(kv - q for q, kv in step) < 0:
                    raise ValueError(f"{trace}: {step}: a request's kv is at least its q")
                # a request's entries, no entry two requests'; its tokens read the same, each the first it
                # sees
                drawn = torch.randperm(pages, generator=generator, device=generator.device, dtype=torch.int32)
                indices = torch.full((sum(q for q, _ in step), 1, topk), -1, dtype=torch.int32)
                row = start = 0
                for q, kv in step:
                    entries = drawn[start : start + min(kv, topk)]
                    start += min(kv, topk)
                    for t in range(q):
                        seen = min(kv - q + 1 + t, topk)
                        indices[row, 0, :seen] = entries[:seen]
                        row += 1
                queries = torch.randn(row, heads, d_qk, generator=generator).to(dtype["q_nope"])
                inputs = scalars | {
                    "q_nope": queries[..., :d_v],
                    "q_rope": queries[..., d_v:],
                    "kv": cache,
                    "indices": indices,
                    "topk_length": None,
                }
                groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups

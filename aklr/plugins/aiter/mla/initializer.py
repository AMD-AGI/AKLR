# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload
from aklr.core.operator.baseline import ROTATING_BUFFER_MB

SCHEDULE = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)
MAX_ROWS = 16384  # the most rows vLLM batches (max_num_batched_tokens), which it sizes aiter's schedule for
# the KV cache's sizes: triton compiles a kernel one way for a cache within 2 GB and another past it
CACHES_MB = (ROTATING_BUFFER_MB, 4096)


class MlaDecodeFwdInitializer(Initializer):
    """Inputs as vLLM makes them, one group per step of the workload's traces. A trace is of a model and its
    traffic, whatever engine serves it: its first line what the
    model fixes, then a line per step, each request's [q, kv], its query rows and the KV its last row sees.

        {"model": "zai-org/GLM-5.3", "topk": 2048}
        [[6, 18]]
        [[6, 58749]]

    A step is one call: a row per query row, row t of a request's q seeing kv - q + 1 + t of its KV, at most
    topk, the entries sparse attention picks. The q rows of a request read the same entries, as the tokens
    of a step of MTP do, each the first it sees of them; two requests read none in common. So a trace says
    by q how many rows share their KV: 2 requests of 6, 3 of 4 and 12 of 1 are each a call of 12 rows, and
    read 2, 3 and 12 times topk entries. A file holds one kind of step, c requests of mtp rows each
    (traces/glm53.agentx.c2.mtp6.jsonl), and a workload names every kind that has its rows: the calls are of
    one shape, so one kernel runs them all. What an engine adds is here, not in the trace: the KV cache, of
    each size in CACHES_MB, or as large as the fullest step's requests need where that is more, every step a
    group of inputs in each; aiter's schedule, made as vLLM makes it and sized as vLLM sizes it (MAX_ROWS).
    The workload fixes heads, d_qk and d_v. q and the KV cache are N(0, 1) in fp8, their scales 1; a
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
        if not {"heads", "d_qk", "d_v"} <= sizes.keys():
            raise ValueError("a workload fixes heads, d_qk and d_v: no trace has them")
        heads, d_qk, d_v = sizes["heads"], sizes["d_qk"], sizes["d_v"]
        scalars: dict[str, Any] = {}
        dtype: dict[str, torch.dtype | None] = {}
        for name, arg in self.definition.inputs.items():
            written = workload.inputs.get(name)
            if isinstance(arg, Scalar):
                # as the workload has it; not written, the one value it is taken at, or as left out
                unwritten = arg.values[0] if arg.values else arg.default
                scalars[name] = written.value if isinstance(written, ScalarValue) else unwritten
            else:
                # the workload's dtype, None for one not passed; not written, its first
                dtype[name] = written.dtype if isinstance(written, TensorValue) else arg.dtypes[0]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        entry_bytes = d_qk * torch.empty(0, dtype=dtype["kv_buffer"]).element_size()
        fullest = max(sum(kv for _, kv in step) for _, _, step in steps)
        groups = []
        for megabytes in CACHES_MB:
            pages = max(fullest, -(-megabytes * 2**20 // entry_bytes))
            cache = torch.randn(pages, 1, 1, d_qk, generator=generator).to(dtype["kv_buffer"])
            for trace, topk, step in steps:
                seen = [kv - q + 1 + t for q, kv in step for t in range(q)]
                if min(seen) < 1:
                    raise ValueError(f"{trace}: {step}: a request's kv is at least its q")
                n_tokens = len(seen)
                if n_tokens > MAX_ROWS:
                    raise ValueError(
                        f"{trace}: a step of {n_tokens} rows, more than vLLM batches, {MAX_ROWS}"
                    )
                lengths = torch.tensor(seen, dtype=torch.int32).clamp(max=topk)
                # a request's entries, no entry two requests'; its tokens read the same, each the first it
                # sees
                drawn = torch.randperm(pages, generator=generator, device=generator.device, dtype=torch.int32)
                lists, start = [], 0
                for q, kv in step:
                    entries = drawn[start : start + min(kv, topk)]
                    start += min(kv, topk)
                    lists += [entries[: min(kv - q + 1 + t, topk)] for t in range(q)]
                listed = torch.cat(lists)
                kv_indices = torch.zeros(n_tokens * topk, dtype=torch.int32)  # vLLM's: room for topk a row
                kv_indices[: listed.shape[0]] = listed
                inputs = scalars | {
                    "q": torch.randn(n_tokens, heads, d_qk, generator=generator).to(dtype["q"]),
                    "kv_buffer": cache,
                    "o": torch.zeros(n_tokens, heads, d_v, dtype=dtype["o"]),
                    "qo_indptr": torch.arange(n_tokens + 1, dtype=torch.int32),
                    "kv_indptr": torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32),
                    "kv_indices": kv_indices,
                    "kv_last_page_lens": torch.ones(n_tokens, dtype=torch.int32),
                    "q_scale": torch.ones((), dtype=dtype["q_scale"]),
                    "kv_scale": torch.ones((), dtype=dtype["kv_scale"]),
                }
                if dtype["work_meta_data"] is None:
                    inputs |= dict.fromkeys(SCHEDULE)
                else:
                    inputs |= _schedule(inputs, int(lengths.max()))
                groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups


def _schedule(inputs: dict[str, Any], longest: int) -> dict[str, torch.Tensor]:
    """aiter's schedule for these inputs, as vLLM makes it for sparse attention (rocm_aiter_mla_sparse.py):
    buffers sized once for MAX_ROWS rows, filled for this call's rows.
    """
    from aiter import get_mla_metadata_info_v1, get_mla_metadata_v1  # on use: AKLR also loads without aiter

    q, kv = inputs["q"], inputs["kv_buffer"]
    sizes = get_mla_metadata_info_v1(
        MAX_ROWS, 1, q.shape[1], q.dtype, kv.dtype, is_sparse=True, fast_mode=True
    )
    buffers = {
        name: torch.empty(size, dtype=dtype) for name, (size, dtype) in zip(SCHEDULE, sizes, strict=True)
    }
    get_mla_metadata_v1(
        inputs["qo_indptr"],
        inputs["kv_indptr"],
        inputs["kv_last_page_lens"],
        q.shape[1],
        1,
        True,
        buffers["work_meta_data"],
        buffers["work_info_set"],
        buffers["work_indptr"],
        buffers["reduce_indptr"],
        buffers["reduce_final_map"],
        buffers["reduce_partial_map"],
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=1,
        uni_seqlen_qo=1,
        fast_mode=True,
        max_split_per_batch=1 << (max(1, longest // 128) - 1).bit_length(),  # vLLM's, short of its cap by CUs
        dtype_q=q.dtype,
        dtype_kv=kv.dtype,
    )
    return buffers

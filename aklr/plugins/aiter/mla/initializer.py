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
MAX_ROWS = 16384  # the most rows the engine batches, which it sizes aiter's schedule for
# the KV cache's sizes: triton compiles a kernel one way for a cache within 2 GB and another past it
CACHES_MB = (ROTATING_BUFFER_MB, 4096)


class MlaDecodeFwdInitializer(Initializer):
    """Inputs as the engine makes them, one group per step of the workload's traces. A trace is of a model
    and its traffic, whatever engine serves it: its first line what the model fixes, then a line per step,
    each request's [q, kv], its query rows and its tokens, theirs included.

        {"model": "zai-org/GLM-5.3", "topk": 2048}
        [[6, 18]]
        [[6, 58749]]

    A step is one call. With topk, sparse attention: each query row is a request of its own, row t of a
    request's q seeing kv - q + 1 + t of its KV, at most topk, the entries sparse attention picks. The q
    rows of a request read the same entries, as the tokens of a step of MTP do, each the first it sees of
    them; two requests read none in common. So a trace says by q how many rows share their KV: 2 requests
    of 6, 3 of 4 and 12 of 1 are each a call of 12 rows, and read 2, 3 and 12 times topk entries. Without
    topk, plain attention: a request is one of aiter's, its q rows its queries, the last q of its kv
    tokens, reading all of its entries, as decode (q 1) and the verify of draft tokens do; every request
    of a step has as many queries. With the workload's cp_world_size past 1 the request's entries are
    those of its tokens the workload's cp_rank holds, round robin, and g_kv_indptr counts its kv. A file
    holds one kind of step, c requests of mtp rows each (traces/glm53.agentx.c2.mtp6.jsonl), and a
    workload names every kind that has its rows: the calls are of one shape, so one kernel runs them all.
    What an engine adds is here, not in the trace: the KV cache, of each size in CACHES_MB, or as large as
    the fullest step's requests need where that is more, every step a group of inputs in each; aiter's
    schedule, made as the engine makes it. The workload fixes heads, d_qk and d_v. q and the KV cache are
    N(0, 1) in fp8, their scales 1; a request's entries are drawn from the whole cache.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        if not workload.traces:
            raise NotImplementedError("how many rows a call has and how long their KV is, is in a trace")
        steps = []  # of every trace: the file, its topk or None, the step
        for trace in workload.traces:
            lines = (Path(__file__).parent / trace).read_text().splitlines()
            settings, *its_steps = (json.loads(line) for line in lines if line.strip())
            steps += [(trace, settings.get("topk"), step) for step in its_steps]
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
        ranks, rank = scalars["cp_world_size"], scalars["cp_rank"]
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        entry_bytes = d_qk * torch.empty(0, dtype=dtype["kv_buffer"]).element_size()
        fullest = max(sum(_entries(kv, topk, ranks, rank) for _, kv in step) for _, topk, step in steps)
        groups = []
        for megabytes in CACHES_MB:
            pages = max(fullest, -(-megabytes * 2**20 // entry_bytes))
            cache = torch.randn(pages, 1, 1, d_qk, generator=generator).to(dtype["kv_buffer"])
            for trace, topk, step in steps:
                if any(kv < q for q, kv in step):
                    raise ValueError(f"{trace}: {step}: a request's kv is at least its q")
                drawn = torch.randperm(pages, generator=generator, device=generator.device, dtype=torch.int32)
                if topk is None:
                    layout = _plain(trace, step, ranks, rank, drawn)
                else:
                    if ranks != 1:
                        raise ValueError(f"{trace}: sparse attention is taken without context parallel")
                    layout = _sparse(step, topk, drawn)
                n_tokens = layout["qo_indptr"][-1].item()
                if n_tokens > MAX_ROWS:
                    raise ValueError(
                        f"{trace}: a step of {n_tokens} rows, more than the engine batches, {MAX_ROWS}"
                    )
                inputs = (
                    scalars
                    | layout
                    | {
                        "q": torch.randn(n_tokens, heads, d_qk, generator=generator).to(dtype["q"]),
                        "kv_buffer": cache,
                        "o": torch.zeros(n_tokens, heads, d_v, dtype=dtype["o"]),
                        "q_scale": torch.ones((), dtype=dtype["q_scale"]),
                        "kv_scale": torch.ones((), dtype=dtype["kv_scale"]),
                    }
                )
                if dtype["work_meta_data"] is None:
                    inputs |= dict.fromkeys(SCHEDULE)
                elif topk is None:
                    inputs |= _plain_schedule(inputs)
                else:
                    inputs |= _sparse_schedule(inputs, int(inputs["kv_indptr"].diff().max()))
                groups.append({name: inputs[name] for name in self.definition.inputs})
        return groups


def _entries(kv: int, topk: int | None, ranks: int, rank: int) -> int:
    """The KV entries the cache is to hold for a request of the trace: this rank's share of its tokens, or
    with topk all of them, though it reads at most topk.
    """
    return kv if topk is not None else len(range(rank, kv, ranks))


def _sparse(step: list[list[int]], topk: int, drawn: torch.Tensor) -> dict[str, Any]:
    """The rows' layout as the engine makes it for sparse attention: a row a request, each listed apart, with
    room for topk entries a row; a request's entries, no entry two requests', its tokens read the same,
    each the first it sees.
    """
    lists, start = [], 0
    for q, kv in step:
        entries = drawn[start : start + min(kv, topk)]
        start += min(kv, topk)
        lists += [entries[: min(kv - q + 1 + t, topk)] for t in range(q)]
    listed = torch.cat(lists)
    n_tokens = len(lists)
    kv_indices = torch.zeros(n_tokens * topk, dtype=torch.int32)  # the engine's: room for topk a row
    kv_indices[: listed.shape[0]] = listed
    lengths = torch.tensor([entries.shape[0] for entries in lists])
    return {
        "qo_indptr": torch.arange(n_tokens + 1, dtype=torch.int32),
        "kv_indptr": torch.nn.functional.pad(lengths.cumsum(0), (1, 0)).to(torch.int32),
        "kv_indices": kv_indices,
        "kv_last_page_lens": torch.ones(n_tokens, dtype=torch.int32),
        "max_seqlen_q": 1,
        "g_kv_indptr": None,
    }


def _plain(trace: str, step: list[list[int]], ranks: int, rank: int, drawn: torch.Tensor) -> dict[str, Any]:
    """The requests' layout for plain attention: each request's queries back to back, and its entries, this
    rank's share of its tokens, no entry two requests'.
    """
    queries = [q for q, _ in step]
    if len(set(queries)) != 1:
        raise ValueError(f"{trace}: {step}: the requests of a step have as many queries")
    if any(kv - q < rank for q, kv in step):
        raise ValueError(f"{trace}: {step}: a request's first query sees none of rank {rank}'s entries")
    local = torch.tensor([_entries(kv, None, ranks, rank) for _, kv in step])
    cumulative = torch.tensor([0, *queries]).cumsum(0)
    return {
        "qo_indptr": cumulative.to(torch.int32),
        "kv_indptr": torch.nn.functional.pad(local.cumsum(0), (1, 0)).to(torch.int32),
        "kv_indices": drawn[: int(local.sum())].clone(),
        "kv_last_page_lens": torch.ones(len(step), dtype=torch.int32),
        "max_seqlen_q": queries[0],
        "g_kv_indptr": (
            None if ranks == 1 else torch.tensor([0] + [kv for _, kv in step]).cumsum(0).to(torch.int32)
        ),
    }


def _sparse_schedule(inputs: dict[str, Any], longest: int) -> dict[str, torch.Tensor]:
    """aiter's schedule for these inputs, as the engine makes it for sparse attention:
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
        max_split_per_batch=1 << (max(1, longest // 128) - 1).bit_length(),  # short of its cap by CUs
        dtype_q=q.dtype,
        dtype_kv=kv.dtype,
    )
    return buffers


def _plain_schedule(inputs: dict[str, Any]) -> dict[str, Any]:
    """aiter's schedule for these inputs, as the engine's aiter MLA backend makes it:
    as many parts a request at most as the GPU has CUs, which it passes as num_kv_splits too, round robin
    with context parallel.
    """
    from aiter import get_mla_metadata_info_v1, get_mla_metadata_v1  # on use: AKLR also loads without aiter

    q, kv, queries = inputs["q"], inputs["kv_buffer"], inputs["max_seqlen_q"]
    requests = inputs["kv_indptr"].shape[0] - 1
    splits = torch.cuda.get_device_properties(q.device).multi_processor_count
    sizes = get_mla_metadata_info_v1(
        requests,
        queries,
        q.shape[1],
        q.dtype,
        kv.dtype,
        is_sparse=False,
        fast_mode=True,
        max_split_per_batch=splits,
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
        False,
        buffers["work_meta_data"],
        buffers["work_info_set"],
        buffers["work_indptr"],
        buffers["reduce_indptr"],
        buffers["reduce_final_map"],
        buffers["reduce_partial_map"],
        page_size=1,
        kv_granularity=16,
        max_seqlen_qo=queries,
        uni_seqlen_qo=queries,
        fast_mode=True,
        max_split_per_batch=splits,
        intra_batch_mode=False,
        is_cp_round_robin=inputs["cp_world_size"] > 1,
        dtype_q=q.dtype,
        dtype_kv=kv.dtype,
    )
    return buffers | {"num_kv_splits": splits}

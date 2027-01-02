# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload
from aklr.core.operator.baseline import ROTATING_BUFFER_MB

NOPE, ROPE = 448, 64  # values of a packed row, and of the RoPE part after them
SCALE_VALUES = 64  # that one scale is of
SCHEDULE = (
    "work_meta_data",
    "work_indptr",
    "work_info_set",
    "reduce_indptr",
    "reduce_final_map",
    "reduce_partial_map",
)
MAX_ROWS = 16384  # the most rows the engine batches, which it sizes aiter's schedule for
MI355X_CUS = 256  # what a schedule is sized for where there is no GPU to ask
# the KV cache's sizes: triton compiles a kernel one way for a cache within 2 GB and another past it
CACHES_MB = (ROTATING_BUFFER_MB, 4096)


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


def _unfilled_schedule(tiles: int, device: torch.device) -> dict[str, torch.Tensor]:
    """A schedule of as many tiles of queries, its buffers of aiter's sizes and not filled: for compiling
    ahead without a GPU, which reads no values. aiter makes none there.
    """
    splits = MI355X_CUS
    sizes = ((2,), (splits + 1,), (tiles + splits - 1, 8), (tiles + 1,), (tiles, 2), (tiles + splits,))
    types = (torch.uint64, *(torch.int32,) * 5)
    return {
        name: torch.empty(size, dtype=dtype, device=device)
        for name, size, dtype in zip(SCHEDULE, sizes, types, strict=True)
    }


def _sparse_schedule(inputs: dict[str, Any], longest: int) -> dict[str, torch.Tensor]:
    """aiter's schedule for these inputs, as the engine makes it for sparse attention:
    buffers sized once for MAX_ROWS rows, filled for this call's rows. On the GPU wherever the inputs are, as
    aiter makes it there.
    """
    if not torch.cuda.is_available():
        return _unfilled_schedule(MAX_ROWS, inputs["q"].device)
    from aiter import get_mla_metadata_info_v1, get_mla_metadata_v1  # on use: AKLR also loads without aiter

    q, kv = inputs["q"], inputs["kv_buffer"]
    device = q.device if q.is_cuda else torch.device("cuda")
    sizes = get_mla_metadata_info_v1(
        MAX_ROWS, 1, q.shape[1], q.dtype, kv.dtype, is_sparse=True, fast_mode=True
    )
    buffers = {
        name: torch.empty(size, dtype=dtype, device=device)
        for name, (size, dtype) in zip(SCHEDULE, sizes, strict=True)
    }
    get_mla_metadata_v1(
        inputs["qo_indptr"].to(device),
        inputs["kv_indptr"].to(device),
        inputs["kv_last_page_lens"].to(device),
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
    with context parallel. On the GPU, as _sparse_schedule's.
    """
    if not torch.cuda.is_available():
        tiles = (inputs["kv_indptr"].shape[0] - 1) * inputs["max_seqlen_q"]
        return _unfilled_schedule(tiles, inputs["q"].device) | {"num_kv_splits": MI355X_CUS}
    from aiter import get_mla_metadata_info_v1, get_mla_metadata_v1  # on use: AKLR also loads without aiter

    q, kv, queries = inputs["q"], inputs["kv_buffer"], inputs["max_seqlen_q"]
    device = q.device if q.is_cuda else torch.device("cuda")
    requests = inputs["kv_indptr"].shape[0] - 1
    splits = torch.cuda.get_device_properties(device).multi_processor_count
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
        name: torch.empty(size, dtype=dtype, device=device)
        for name, (size, dtype) in zip(SCHEDULE, sizes, strict=True)
    }
    get_mla_metadata_v1(
        inputs["qo_indptr"].to(device),
        inputs["kv_indptr"].to(device),
        inputs["kv_last_page_lens"].to(device),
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


def _complete_inputs(initializer: Initializer, point: dict[str, Any], made: dict[str, Any]) -> dict[str, Any]:
    """Every input in order: what the point writes, what was made, then the defaults."""
    inputs = initializer.definition.inputs
    written = {name: value for name, value in point.items() if isinstance(inputs.get(name), Scalar)}
    return {name: (made | written).get(name, getattr(arg, "default", None)) for name, arg in inputs.items()}


def _fp8_of(workload: Workload, name: str) -> torch.dtype:
    value = workload.inputs.get(name)
    return (value.dtype if isinstance(value, TensorValue) else None) or torch.float8_e4m3fn


def _packed(
    shape: tuple[int, ...], dtype: torch.dtype, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows of N(0, 1) values, times a power of 2 a row, in the packed layout and their RoPE part: the
    smallest power of 2 that keeps 64 values in fp8's range is their scale, stored twice.
    """
    magnitude = torch.exp2(torch.randint(-2, 2, (*shape, 1), generator=generator).float())
    values = torch.randn(*shape, NOPE + ROPE, generator=generator) * magnitude
    blocks = values[..., :NOPE].unflatten(-1, (-1, SCALE_VALUES))
    largest = blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scales = torch.exp2((largest / torch.finfo(dtype).max).log2().ceil())
    parts = [
        (blocks / scales).flatten(-2).to(dtype).view(torch.uint8),
        scales.expand(*scales.shape[:-1], 2).flatten(-2).to(torch.float8_e8m0fnu).view(torch.uint8),
    ]
    padding = torch.zeros(*shape, NOPE + ROPE - sum(part.shape[-1] for part in parts), dtype=torch.uint8)
    packed = torch.cat((*parts, padding), dim=-1).view(dtype)
    return packed, values[..., NOPE:].contiguous().to(torch.bfloat16)


def _entries_of(
    point: dict[str, Any], cached: int, requests: int, generator: torch.Generator
) -> dict[str, torch.Tensor]:
    """kv_page_indices, drawn from as many entries as are cached, and the offsets of each request's part,
    those past the last request at its end.
    """
    entries = point["kv_entries"]
    lengths = _uneven(entries, requests, entries)
    if min(lengths) == 0:
        raise ValueError(f"{entries} entries do not give each of {requests} requests one")
    lengths += [0] * (point["kv_offsets"] - 1 - requests)
    drawn = torch.randperm(cached, generator=generator, device=generator.device, dtype=torch.int32)
    return {
        "kv_indptr": torch.tensor([0, *lengths]).cumsum(0).to(torch.int32),
        "kv_page_indices": drawn[torch.arange(entries) % cached],
    }


def _uneven(total: int, parts: int, most: int) -> list[int]:
    """total in parts of at most most, the first some twice as large as the others where that leaves each of
    them one.
    """
    first = max(min(-(-2 * total // (parts + 1)), total - parts + 1, most), 0)
    each, larger = divmod(total - first, max(parts - 1, 1))
    sizes = [first, *(each + (i < larger) for i in range(parts - 1))]
    if sum(sizes) != total or max(sizes) > most:
        raise ValueError(f"{total} do not go in {parts} parts of at most {most}")
    return sizes


def _read_points(workload: Workload) -> list[dict[str, Any]]:
    """What the workload writes as one value, by name, with each point of its traces."""
    written: dict[str, Any] = {
        name: value.size for name, value in workload.axes.items() if isinstance(value, FixedValue)
    }
    written |= {
        name: value.value for name, value in workload.inputs.items() if isinstance(value, ScalarValue)
    }
    if not workload.traces:
        return [written]
    traces = [json.loads((Path(__file__).parent / trace).read_text()) for trace in workload.traces]
    return [written | point for trace in traces for point in trace]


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
            cache = torch.empty(pages, 1, 1, d_qk, dtype=dtype["kv_buffer"])
            if torch.cuda.is_available():  # compiling ahead, without one, reads no values
                cache.copy_(torch.randn(cache.shape, generator=generator))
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


class MlaDecodeFwdV4NmInitializer(Initializer):
    """N(0, 1) queries and KV entries, each head and entry at a magnitude of its own, packed as an engine
    packs them, and a N(0, 1) sink. Requests are of uneven numbers of queries and entries, the entries drawn
    from the whole cache.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open and the
    scalars that are not at their default. max_seqlen_q is the most queries of a request where neither names
    it; where one does, no request has more. output_rows is to be the requests times max_seqlen_q: aiter
    takes no other where it does not split the KV. An optional tensor is not passed. q's and kv_buffer's
    dtype is float8_e4m3fn where it is not named.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        groups = []
        for point in _read_points(workload):
            rows, heads, requests = point["n_tokens"], point["heads"], point["requests_plus_one"] - 1
            queries = _uneven(rows, requests, point.get("max_seqlen_q", rows))
            packed, rope = _packed((rows, heads), _fp8_of(workload, "q"), generator)
            cache, cache_rope = _packed(
                (point["pages"], point["page_tokens"], 1), _fp8_of(workload, "kv_buffer"), generator
            )
            made = {
                "q": packed,
                "qrope": rope,
                "kv_buffer": cache,
                "kvrope": cache_rope,
                "output": torch.zeros(point["output_rows"], heads, point["d_out"], dtype=torch.bfloat16),
                "qo_indptr": torch.tensor([0, *queries]).cumsum(0).to(torch.int32),
                "max_seqlen_q": max(queries),
                "sink": torch.randn(heads, generator=generator),
            }
            entries = _entries_of(point, point["pages"] * point["page_tokens"], requests, generator)
            groups.append(_complete_inputs(self, point, made | entries))
        return groups


class MlaDecodeFwdV4NmPsInitializer(Initializer):
    """As MlaDecodeFwdV4NmInitializer's, a query a request. out and lse are passed where the workload names
    them; workspace is not, and the Baseline makes one.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        given = {name for name, value in workload.inputs.items() if getattr(value, "dtype", None) is not None}
        groups = []
        for point in _read_points(workload):
            rows, heads = point["n_tokens"], point["heads"]
            packed, rope = _packed((rows, heads), _fp8_of(workload, "q_packed"), generator)
            cache, cache_rope = _packed((point["pages"],), _fp8_of(workload, "kv_packed"), generator)
            made = {
                "q_packed": packed,
                "q_rope": rope,
                "kv_packed": cache,
                "kv_rope": cache_rope,
                "sink": torch.randn(heads, generator=generator),
            }
            if "out" in given:
                made["out"] = torch.zeros(rows, heads, point["d_out"], dtype=torch.bfloat16)
            if "lse" in given:
                made["lse"] = torch.zeros(rows, heads)
            groups.append(
                _complete_inputs(self, point, made | _entries_of(point, point["pages"], rows, generator))
            )
        return groups

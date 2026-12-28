# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import json
from pathlib import Path
from typing import Any

import torch

from aklr.core.operator import FixedValue, Initializer, Scalar, ScalarValue, TensorValue, Workload

QUERY_TILE = 256  # queries of a work at most, and rows of the partials each work has
ENTRY_TILE = 16  # a work's KV entries are cut at multiples of it


def _make_cache(
    sizes: dict[str, Any], dtypes: dict[str, torch.dtype | None], generator: torch.Generator
) -> dict[str, Any]:
    """The queries, and the cache of paged attention with its scales where it is of 8 bits."""
    blocks, heads, tokens, lanes = (sizes[name] for name in ("n_blocks", "kv_heads", "block_tokens", "lanes"))
    q_dtype = dtypes.get("Q") or torch.bfloat16
    k_dtype = dtypes.get("K") or q_dtype
    made: dict[str, Any] = {
        "Q": torch.randn(sizes["n_queries"], sizes["heads"], sizes["head_dim"], generator=generator)
    }
    made["Q"] = made["Q"].to(q_dtype)
    shapes = {
        "K": (blocks, heads, sizes["key_chunks"], tokens, lanes),
        "V": (blocks, heads, sizes["value_chunks"], sizes["head_dim"], lanes),
    }
    for name, shape in shapes.items():
        dtype = dtypes.get(name) or k_dtype
        whole = not dtype.is_floating_point
        if whole:
            bounds = torch.iinfo(dtype)
            made[name] = torch.randint(bounds.min, bounds.max + 1, shape, generator=generator).to(dtype)
        else:
            made[name] = torch.randn(shape, generator=generator).to(dtype)
        if dtype.itemsize == 1:
            scale = 0.5 + torch.rand(blocks, heads, tokens, generator=generator)
            made[f"{name}_QScale"] = scale / 64 if whole else scale
    return made


def _make_table(sizes: dict[str, Any], generator: torch.Generator) -> dict[str, Any]:
    rows, columns = sizes["table_rows"], sizes["table_columns"]
    stride = sizes.get("block_tables_stride0", columns)
    table = _draw(sizes["n_blocks"], rows * stride, generator).view(rows, stride)
    return {"block_tables": table[:, :columns], "block_tables_stride0": stride}


def _make_schedule(
    sizes: dict[str, Any], queries: list[int], held: list[int], causal: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """work_indptr and work_info_set for sequences of that many queries and KV entries."""
    workers, room = sizes["n_workers_plus_one"] - 1, sizes["n_works"]
    tiles = _make_tiles(queries, held, causal)
    share = -(-sum(end - start for *_, start, end in tiles) // workers)
    share = max(-(-share // ENTRY_TILE), 1) * ENTRY_TILE
    shared = sizes["heads"] // sizes["kv_heads"]  # query heads to a head of the cache
    works: list[list[int]] = []
    given = [0] * workers  # works of each
    worker, left, partials = 0, share, 0
    for sequence, first_query, end_query, start, end in tiles:
        last_entry = sum(held[: sequence + 1])
        cuts = []  # the worker of each part of the tile, and its entries
        at = start
        while at < end:
            if left < ENTRY_TILE and worker < workers - 1:
                worker, left = worker + 1, share
            stop = end if worker == workers - 1 else min(end, at + left // ENTRY_TILE * ENTRY_TILE)
            cuts.append((worker, at, stop))
            left -= stop - at
            at = stop
        for owner, first, stop in cuts:
            place = -1 if len(cuts) == 1 else partials * QUERY_TILE
            partials += len(cuts) > 1
            after = 0 if stop == end else last_entry - stop
            for head in range(0, sizes["heads"], shared):
                heads = (head + shared) << 16 | head
                works.append([sequence, place, first_query, end_query, first, stop, after, heads])
            given[owner] += sizes["kv_heads"]
    if len(works) > room or partials * QUERY_TILE > sizes["partial_rows"]:
        raise ValueError(
            f"the schedule needs {len(works)} works and {partials * QUERY_TILE} partial rows,"
            f" of {room} and {sizes['partial_rows']}"
        )
    info = torch.zeros(room, sizes["work_fields"], dtype=torch.int32)
    info[: len(works)] = torch.tensor(works, dtype=torch.int32)
    return _offsets(given), info


def _make_tiles(queries: list[int], held: list[int], causal: bool) -> list[tuple[int, int, int, int, int]]:
    """Each tile: its sequence, its first query and their end, and the first entry they see and their end."""
    tiles = []
    query, entry = 0, 0
    for sequence, (count, entries) in enumerate(zip(queries, held, strict=True)):
        for start in range(0, count, QUERY_TILE):
            stop = min(start + QUERY_TILE, count)
            seen = entries - count + stop if causal else entries
            tiles.append((sequence, query + start, query + stop, entry, entry + seen))
        query, entry = query + count, entry + entries
    return tiles


def _complete_inputs(
    initializer: Initializer, group: dict[str, Any], point: dict[str, Any]
) -> dict[str, Any]:
    """The group with every input in order: what the point writes, what was made, then the defaults."""
    inputs = initializer.definition.inputs
    written = {name: value for name, value in point.items() if isinstance(inputs.get(name), Scalar)}
    return {name: (group | written).get(name, getattr(arg, "default", None)) for name, arg in inputs.items()}


def _draw(count: int, needed: int, generator: torch.Generator) -> torch.Tensor:
    """needed numbers below count in a random order, none twice before every one was drawn."""
    order = torch.randperm(count, generator=generator, device=generator.device, dtype=torch.int32)
    return order[torch.arange(needed) % count]


def _split_unevenly(total: int, parts: int) -> list[int]:
    """total in parts, the first some twice as large as the others."""
    first = total if parts == 1 else min(total, -(-2 * total // (parts + 1)))
    each, larger = divmod(total - first, max(parts - 1, 1))
    return [first, *(each + (i < larger) for i in range(parts - 1))]


def _offsets(lengths: list[int]) -> torch.Tensor:
    return torch.tensor([0, *lengths]).cumsum(0).to(torch.int32)


def _read_dtypes(workload: Workload) -> dict[str, torch.dtype | None]:
    return {name: value.dtype for name, value in workload.inputs.items() if isinstance(value, TensorValue)}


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


class PaFwdInitializer(Initializer):
    """N(0, 1) queries, keys and values, an 8-bit cache with a scale a token, blocks drawn from the whole
    cache. The first sequence fills its row of the table and each other one holds half of it or more. A row
    of the table past the sequences' is of blocks too, which no sequence reads.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open and the
    scalars that are not at their default; block_tables_stride0 is table_columns where neither names it, and
    max_qlen the most queries of a sequence, or more. qo_indptr is not passed unless the workload names it.
    Q's dtype is bf16 where it is not named, and K's and V's follow it.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = _read_dtypes(workload)
        groups = []
        for point in _read_points(workload):
            group = _make_cache(point, dtypes, generator) | _make_table(point, generator)
            lengths = _split_unevenly(point["n_queries"], point["n_seqs"])
            if dtypes.get("qo_indptr") is not None:
                group |= {"qo_indptr": _offsets(lengths), "max_qlen": max(lengths)}
            tokens = point["table_columns"] * point["block_tokens"]
            held = torch.randint(tokens - tokens // 2, tokens + 1, (point["n_seqs"],), generator=generator)
            held[0] = tokens
            group["context_lens"] = torch.maximum(held, torch.tensor(lengths)).to(torch.int32)
            if int(group["context_lens"].max()) > tokens:
                raise ValueError(f"a sequence of {max(lengths)} queries needs more than {tokens} tokens")
            group = _complete_inputs(self, group, point)
            if group["qo_indptr"] is not None and max(lengths) > group["max_qlen"]:
                raise ValueError(f"a sequence has {max(lengths)} queries, more than max_qlen")
            groups.append(group)
        return groups


class MlaPrefillPsInitializer(Initializer):
    """N(0, 1) queries, keys and values, entries drawn from the whole cache, and a schedule that deals the
    KV out evenly: a sequence's queries go in tiles of QUERY_TILE, a tile's entries to as many workers as
    it takes, in a work for each head of the cache. Sequences are of uneven lengths, each with as many
    entries as queries or more.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open, and may
    name the scalars: is_causal is else True, softmax_scale d_qk ** -0.5 and max_seqlen_q the most queries of
    a sequence. The scales are not passed unless the workload names them. Q's, K's and V's dtype is fp8 where
    it is not named.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = _read_dtypes(workload)
        groups = []
        for point in _read_points(workload):
            rows, heads, pages, entries = (
                point[name] for name in ("n_queries", "heads", "n_pages", "n_entries")
            )
            sequences = point["n_offsets"] - 1
            if entries < rows:
                raise ValueError(f"{rows} queries need as many KV entries, of {entries}")
            queries = _split_unevenly(rows, sequences)
            more = _split_unevenly(entries - rows, sequences)
            held = [own + added for own, added in zip(queries, more, strict=True)]
            shapes = {
                "Q": (rows, heads, point["d_qk"]),
                "K": (pages, point["kv_heads"], point["d_qk"]),
                "V": (pages, point["kv_heads"], point["d_v"]),
            }
            group: dict[str, Any] = {
                name: torch.randn(shape, generator=generator).to(dtypes.get(name) or torch.float8_e4m3fn)
                for name, shape in shapes.items()
            }
            for name in ("q_scale", "k_scale", "v_scale"):
                if dtypes.get(name) is not None:
                    group[name] = 0.5 + torch.rand((), generator=generator)
            causal = point.get("is_causal", True)
            work_indptr, works = _make_schedule(point, queries, held, causal)
            group |= {
                "qo_indptr": _offsets(queries),
                "kv_indptr": _offsets(held),
                "kv_page_indices": _draw(pages, entries, generator),
                "work_indptr": work_indptr,
                "work_info_set": works,
                "max_seqlen_q": max(queries),
                "softmax_scale": point["d_qk"] ** -0.5,
                "is_causal": causal,
                "splitData": torch.zeros(point["partial_rows"], heads, point["d_v"]),
                "splitLse": torch.zeros(point["partial_rows"], heads),
                "output": torch.zeros(rows, heads, point["d_v"], dtype=torch.bfloat16),
            }
            groups.append(_complete_inputs(self, group, point))
        return groups


class MlaReduceInitializer(Initializer):
    """N(0, 1) partial outputs and lse, groups of uneven numbers of partials and, with reduce_final_map, of
    queries. An eighth of the partials past a group's first have no weight: zeros and an lse of -inf.

    A trace is a JSON list of points, each an object that names every axis the workload leaves open, and may
    name the scalars: max_seqlen_q is else the most queries of a group, and num_kv_splits its most partials.
    reduce_final_map is passed unless the workload writes it as not, and final_lse only where the workload
    names it; without the map each group has as many queries as a partial has rows. final_output's dtype is
    bf16 where it is not named.
    """

    def generate(self, workload: Workload, seed: int) -> list[dict[str, Any]]:
        generator = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
        dtypes = _read_dtypes(workload)
        mapped = dtypes.get("reduce_final_map", torch.int32) is not None
        groups = []
        for point in _read_points(workload):
            rows, heads, partials, finals = (
                point[name] for name in ("partial_rows", "heads", "n_partials", "final_rows")
            )
            count = point["n_groups_plus_one"] - 1
            room = rows // partials  # rows of a partial
            merged = _split_unevenly(partials, count)
            queries = [min(own, room) for own in _split_unevenly(finals, count)] if mapped else [room] * count
            if sum(queries) > finals or min(merged) < (1 if mapped else 2):
                raise ValueError(f"{partials} partials of {room} rows do not make {count} groups of {finals}")
            places = torch.arange(partials)
            if mapped:
                places = torch.randperm(partials, generator=generator, device=generator.device)
            indptr = _offsets(merged)
            output = torch.randn(rows, heads, point["d_v"], generator=generator)
            lse = torch.randn(rows, heads, generator=generator)
            weightless = torch.rand(rows, heads, generator=generator) < 1 / 8
            for first in places[indptr[:-1].long()].tolist():
                weightless[first * room : (first + 1) * room] = False
            group: dict[str, Any] = {
                "partial_output": output.masked_fill(weightless[..., None], 0.0),
                "partial_lse": lse.masked_fill(weightless, -torch.inf),
                "reduce_indptr": indptr,
                "reduce_partial_map": (places * room).to(torch.int32),
                "max_seqlen_q": max(queries),
                "num_kv_splits": max(merged),
                "final_output": torch.zeros(
                    finals, heads, point["d_v"], dtype=dtypes.get("final_output") or torch.bfloat16
                ),
            }
            if mapped:
                bounds = _offsets(queries)
                final_map = torch.zeros(point["map_rows"], point["map_fields"], dtype=torch.int32)
                final_map[:count] = torch.stack((bounds[:-1], bounds[1:]), dim=1)
                group["reduce_final_map"] = final_map
            if dtypes.get("final_lse") is not None:
                group["final_lse"] = torch.zeros(finals, heads)
            groups.append(_complete_inputs(self, group, point))
        return groups

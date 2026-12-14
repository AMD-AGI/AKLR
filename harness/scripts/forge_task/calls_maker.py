# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A maker of serving's inputs from a framework function's captured calls (`serve_trace.sh --calls`,
fuse_kernel/capture/fk_calls.py), for `prepare --served-maker <this file>:make`: an op whose served inputs are not a
routing (an attention's index streams, its row lengths) is timed on the calls serving made.

A workload's sets are the captured calls at its rows (the first dimension of the first tensor argument), spread over
the run, each the tensors the capture kept, by the op's input names. A tensor the capture only described (a KV pool,
a weight: too large to keep) is left to the contract's draw: the driver puts a set's tensor in place only where its
shape is the draw's, so a workload's rows must be a captured row count (eager serving's need not be a graph size:
286 where the graphs serve 288).

An index stream into a pool the contract draws smaller than serving's (a KV cache of 500k pages against a few
thousand) is moved into the contract's pool: the pages it reads, in their order, spread evenly over the contract's
pages, each slot at its place in its page (a page's slots read together stay together, distinct pages stay
distinct). A pool's slots are all its dimensions but the last, its page all of them but the first and the last; a
call whose pool pages are not the contract's (a layer of another compression) or that reads more pages than the
contract holds is left out. Negative indices (padding) stay as they are.

The capture is `<schema file less .json>.calls/` beside the schema (a forge's regime: the forge container sees it
there), its settings that directory's maker.json, {"rename": {captured: input}, "require": [input],
"slots": {index: pool}}; the environment overrides both (a run by hand):

    FK_CALLS_DIR      the capture's directory
    FK_CALLS_RENAME   captured=input[,...]: the framework's argument names the op names otherwise
    FK_CALLS_REQUIRE  input[,...]: only calls that carry these (a call of the layers with a second segment)
    FK_CALLS_SLOTS    index=pool[,...]: (op names) an index input and the pool input whose slots it holds

A kept tensor of the draw's element count in another shape (a flat index stream the op takes as rows) is viewed at
the draw's shape.
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from pathlib import Path


def _pairs(variable: str, saved: dict) -> dict[str, str]:
    if variable in os.environ:
        return dict(p.split("=", 1) for p in os.environ[variable].split(",") if "=" in p)
    return dict(saved)


def _settings(schema) -> tuple[Path, dict]:
    """The capture's directory and its maker.json's settings."""
    directory = Path(os.environ.get("FK_CALLS_DIR") or Path(schema.path).with_suffix(".calls"))
    saved = directory / "maker.json"
    return directory, json.loads(saved.read_text()) if saved.is_file() else {}


def _rows_axis(schema) -> str | None:
    varying = schema.variable_axes
    return next(
        (n for n in varying if re.search(r"token|rows|^m$|batch", n, re.I)), varying[0] if varying else None
    )


def _shape(schema, workload, name: str) -> list[int]:
    """An input's shape at a workload: its dimensions, an axis name read from the workload or the constants."""
    axes = {**schema.constant_axes, **workload.axes}
    return [int(axes[d]) if isinstance(d, str) else int(d) for d in schema.inputs[name]["shape"]]


def _calls_at(directory: Path, rows: int) -> list[Path]:
    """The capture's files of calls at `rows`, process by process in the order each made them (its fk-calls document
    lists them as its files are numbered)."""
    files = []
    for doc in sorted(directory.glob("*.calls.json")):
        stem = doc.name[: -len(".calls.json")]
        calls = json.loads(doc.read_text()).get("calls", [])
        files += [directory / f"{stem}.{n}.pt" for n, call in enumerate(calls, 1) if call.get("rows") == rows]
    return [f for f in files if f.is_file()]


def moved(indices, served_shape: list[int], contract_shape: list[int]):
    """`indices` (slots of a pool of `served_shape`) as slots of one of `contract_shape`, or a reason it cannot be."""
    import torch

    page, contract_page = 1, 1
    for d in served_shape[1:-1]:
        page *= int(d)
    for d in contract_shape[1:-1]:
        contract_page *= int(d)
    if page != contract_page:
        return f"its pool's pages hold {page} slots, the contract's {contract_page}"
    valid = indices >= 0
    pages = torch.div(indices.long(), page, rounding_mode="floor")
    distinct = pages[valid].unique()
    if not distinct.numel():
        return indices
    if distinct.numel() > contract_shape[0]:
        return f"it reads {distinct.numel()} pages, the contract's pool holds {contract_shape[0]}"
    spread = (torch.arange(distinct.numel()) * (contract_shape[0] // max(distinct.numel(), 1))).long()
    placed = spread[torch.searchsorted(distinct, pages.clamp(min=0))] * page + indices.long() % page
    return torch.where(valid, placed, indices.long()).to(indices.dtype)


def make(schema, workload, sets: int):
    import torch

    directory, saved = _settings(schema)
    rename = _pairs("FK_CALLS_RENAME", saved.get("rename", {}))
    slots = _pairs("FK_CALLS_SLOTS", saved.get("slots", {}))
    captured_name = {op: captured for captured, op in rename.items()}
    required = (
        [n for n in os.environ["FK_CALLS_REQUIRE"].split(",") if n]
        if "FK_CALLS_REQUIRE" in os.environ
        else list(saved.get("require", []))
    )
    axis = _rows_axis(schema)
    if axis is None:
        return []
    out = []
    for path in _calls_at(directory, int(workload.axes[axis])):
        args = torch.load(path, weights_only=False).get("args", {})
        inputs = {
            rename.get(k, k): v
            for k, v in args.items()
            if rename.get(k, k) in schema.inputs and torch.is_tensor(v)
        }
        if not inputs or not all(n in inputs for n in required):
            continue
        for name, tensor in inputs.items():
            shape = _shape(schema, workload, name)
            if list(tensor.shape) != shape and tensor.numel() == math.prod(shape):
                inputs[name] = tensor.reshape(shape)
        for index, pool in slots.items():
            served = args.get(captured_name.get(pool, pool))
            served = (
                list(served.shape)
                if torch.is_tensor(served)
                else served.get("shape")
                if isinstance(served, dict)
                else None
            )
            if index not in inputs or pool not in schema.inputs or not served:
                continue
            result = moved(inputs[index], served, _shape(schema, workload, pool))
            if isinstance(result, str):
                print(f"[calls maker] {path.name} left out: {index} into {pool}: {result}", file=sys.stderr)
                inputs = None
                break
            inputs[index] = result
        if inputs:
            out.append(inputs)
    if len(out) <= sets:
        return out
    return [out[round(i * (len(out) - 1) / (sets - 1))] for i in range(sets)] if sets > 1 else out[:1]

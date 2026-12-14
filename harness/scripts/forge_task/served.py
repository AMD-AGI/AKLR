# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Serving's own inputs for a task: the routes a MoE call is served, from a capture, in place of the contract's draw.

A contract draws a MoE call's `topk_ids` uniformly. Serving does not route that way: a request's verify rows pick
much the same experts, so a served call of n rows reads far fewer distinct experts, each with more rows, and a kernel
tuned on the uniform draw is tuned for a call nobody makes (a 384-expert MoE at 288 rows: 121 experts read a layer in
serving, about 380 under the uniform draw). `served_inputs` builds, for each workload of a schema, a few sets of
serving's routes from a route capture (`ids/e<experts>_k<top_k>/r<rows>/<pid>.pt`, each a list of
`{"topk_ids", "topk_weights", "layer", "step", "rows", ...}`): spread over the layers and steps the capture holds at
the workload's rows, or drawn to the served count of distinct experts measured at those rows (`hits`, `fuse_kernel
routes --hits`: `{experts: {rows: entry}}`) where the capture has none. A workload whose rows neither measured is
named, never filled in from a neighbour (no rows cut or repeated from another count, no count interpolated between two
measured ones: MiniMax-M3.1's chord read 54 experts at 128 rows, serving 92-97), and prepare stops on it: capture
those rows. The driver times and checks each set as a case of its own (`<workload>#served<i>`); AKLR's validate still
checks the contract's draw. The payload says `"served_from": "measured"`, which opcheck --inputs asks of the file.

An op whose serving inputs are not routes, or whose ranks each take inputs of their own, brings its own maker:
`made` calls a function `module:function` (`maker(schema, workload, sets)`, kept with the op) once a workload. A set it
returns is `{input: tensor}`, every rank's inputs, or a list of one such dict a rank, in rank order; the driver hands
each rank its own.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import re
import sys
from pathlib import Path

from .schema import Schema, Workload

FILE = "served_inputs.pt"
SETS = 6


def _axis(schema: Schema, pattern: str) -> str | None:
    return next((name for name in schema.constant_axes if re.search(pattern, name, re.I)), None)


def _rows_axis(schema: Schema) -> str | None:
    varying = schema.variable_axes
    return next(
        (n for n in varying if re.search(r"token|rows|^m$|batch", n, re.I)), varying[0] if varying else None
    )


def _captured(directory: Path) -> list[dict]:
    """One process's captured calls (every rank of a TP group routes the same tokens alike: one is enough)."""
    import torch

    files = sorted(directory.glob("*.pt"))
    return list(torch.load(files[0], weights_only=False)) if files else []


def _spread(entries: list[dict], n: int) -> list[dict]:
    """n entries spread over the layers and steps: evenly along their (layer, step) order."""
    entries = sorted(entries, key=lambda e: (int(e.get("layer", 0)), int(e.get("step", 0))))
    if len(entries) <= n:
        return entries
    return [entries[round(i * (len(entries) - 1) / (n - 1))] for i in range(n)] if n > 1 else entries[:1]


def _drawn(experts: int, top_k: int, rows: int, distinct: float, seed: int) -> dict:
    """Routes of `rows` rows reading about `distinct` experts: each row's top_k distinct experts drawn from a subset
    sized so the rows hit that many; weights normalized per row."""
    import torch

    g = torch.Generator().manual_seed(seed)
    best = None
    for size in range(max(int(distinct), top_k), experts + 1):
        subset = torch.randperm(experts, generator=g)[:size]
        ids = torch.stack([subset[torch.randperm(size, generator=g)[:top_k]] for _ in range(rows)])
        hit = ids.unique().numel()
        if best is None or abs(hit - distinct) < abs(best[1] - distinct):
            best = (ids, hit)
        if hit >= distinct:
            break
    weights = torch.rand(rows, top_k, generator=g)
    return {"topk_ids": best[0].to(torch.int32), "topk_weights": weights / weights.sum(-1, keepdim=True)}


def _sorted_inputs(schema: Schema) -> dict[str, dict]:
    """The schema's inputs drawn as the sorted layout of its routes (``moe_sorted_routes`` fields past topk_ids and
    topk_weights: a call that takes a framework's sort of them), by name: their distribution."""
    found = {}
    for name, spec in schema.inputs.items():
        given = spec.get("distribution")
        for dist in [given] if isinstance(given, dict) else [d[-1] for d in given or ()]:
            if isinstance(dist, dict) and dist.get("kind") == "moe_sorted_routes":
                if dist.get("field") not in ("topk_ids", "topk_weights"):
                    found[name] = dist
    return found


def _layout():
    """AKLR's layout of routes as aiter's moe_sorting sorts them (aklr.core.contract.semantics.moe_sorted_layout)."""
    from aklr.core.contract.semantics import moe_sorted_layout

    return moe_sorted_layout


def _with_layout(entry: dict, sorted_inputs: dict[str, dict], experts: int) -> dict:
    """A set's routes and, where the schema takes them, their sorted layout as aiter's moe_sorting lays them out
    (AKLR's ``moe_sorted_layout``, which the contract draws its own with): served routes with their own sort."""
    if not sorted_inputs or "topk_ids" not in entry or "topk_weights" not in entry:
        return entry
    ids, weights = entry["topk_ids"], entry["topk_weights"]
    block_m = int(next(iter(sorted_inputs.values())).get("block_m", 16))
    rows, top_k = ids.shape
    length = -(-(rows * top_k + experts * block_m - top_k) // block_m) * block_m
    laid = _layout()(ids, weights, experts, block_m, length)
    return {**entry, **{name: laid[dist["field"]] for name, dist in sorted_inputs.items()}}


def _measured(widths: dict) -> dict[int, float]:
    """{rows: experts} of a hits file's measured widths (`fuse_kernel routes --hits`): a bare number (a file from
    before its entries named their source) or a "measured" entry; a "missing" width is none."""
    out = {}
    for rows, entry in widths.items():
        if isinstance(entry, (int, float)):
            out[int(rows)] = float(entry)
        elif (
            isinstance(entry, dict) and entry.get("source") == "measured" and entry.get("experts") is not None
        ):
            out[int(rows)] = float(entry["experts"])
    return out


def build(
    schema: Schema, routes: Path | None, sets: int = SETS, hits: dict | None = None
) -> tuple[dict, list[str]]:
    """{"inputs": {case id: [{input name: tensor}, ...]}, "source": {case id: how}} for the schema's workloads,
    and what was not found. Only inputs the schema has are replaced."""
    experts_axis, top_k_axis, rows_axis = (
        _axis(schema, r"expert"),
        _axis(schema, r"top_?k"),
        _rows_axis(schema),
    )
    if not (experts_axis and top_k_axis and rows_axis):
        return {"inputs": {}, "source": {}}, [
            f"{schema.name}: no experts, top-k or rows axis among {list(schema.axes)}: not a routed call"
        ]
    experts, top_k = int(schema.constant_axes[experts_axis]), int(schema.constant_axes[top_k_axis])
    names = [n for n in ("topk_ids", "topk_weights") if n in schema.inputs]
    if "topk_ids" not in names:
        return {"inputs": {}, "source": {}}, [f"{schema.name}: no topk_ids input: {list(schema.inputs)}"]
    base = routes / "ids" / f"e{experts}_k{top_k}" if routes else None
    captured = (
        {int(d.name[1:]): d for d in base.iterdir() if d.is_dir() and re.fullmatch(r"r\d+", d.name)}
        if base and base.is_dir()
        else {}
    )
    entries_of_hits = (hits or {}).get(experts) or (hits or {}).get(str(experts)) or {}
    measured = _measured(entries_of_hits)
    laid_out = _sorted_inputs(schema)
    out, source, missing = {}, {}, []
    for workload in schema.workloads:
        rows = int(workload.axes[rows_axis])
        entries = _spread(_captured(captured[rows]), sets) if rows in captured else []
        if entries:
            out[workload.case_id] = [
                _with_layout({name: e[name].clone() for name in names if name in e}, laid_out, experts)
                for e in entries
            ]
            layers = sorted({int(e.get("layer", -1)) for e in entries})
            source[workload.case_id] = f"{len(entries)} captured calls at {rows} rows, layers {layers}"
            continue
        distinct = measured.get(rows)
        if distinct is None:
            told = entries_of_hits.get(str(rows), entries_of_hits.get(rows))
            why = told.get("why", "") if isinstance(told, dict) else ""
            missing.append(
                f"{workload.case_id}: {rows} rows measured by neither the route capture nor the hits"
                + (f" ({why})" if why else "")
                + ": capture them (serve_trace.sh --routes at the concurrency that serves them, --glue-off 1 where "
                "a decode glue routes inside itself; fuse_kernel routes --hits), no count is filled in from another"
            )
            continue
        out[workload.case_id] = [
            _with_layout(
                {
                    n: t
                    for n, t in _drawn(experts, top_k, rows, distinct, seed=rows * 100 + i).items()
                    if n in names
                },
                laid_out,
                experts,
            )
            for i in range(sets)
        ]
        source[workload.case_id] = f"{sets} draws reading about {distinct:.0f} experts (the served count)"
    return {"inputs": out, "source": source, "served_from": "measured"}, missing


class MakerError(ValueError):
    """A served-input maker that cannot be loaded, or whose sets are not inputs of the schema."""


def load_maker(spec: str, aklr_root: Path):
    """The function `spec` names: `package.module:function` (a maker kept with its op in the checkout) or
    `path/to/file.py:function`, imported with `aklr_root` first on the path, whose aklr either may import."""
    module_name, _, function_name = spec.rpartition(":")
    if not module_name or not function_name:
        raise MakerError(f"--served-maker {spec}: not module:function")
    if sys.path[:1] != [str(aklr_root)]:
        sys.path.insert(0, str(aklr_root))
    if module_name.endswith(".py"):
        path = Path(module_name).resolve()
        if not path.is_file():
            raise MakerError(f"--served-maker {spec}: no file {path}")
        name = f"forge_task_served_maker_{hashlib.sha256(str(path).encode()).hexdigest()[:8]}"
        loader = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
    else:
        module = importlib.import_module(module_name)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise MakerError(f"--served-maker {spec}: {module_name} has no function {function_name}")
    return function


def _checked(schema: Schema, workload: Workload, made: list, maker: str) -> list:
    """`made`'s sets, each `{input: tensor}` of the schema's inputs or a list of one such dict a rank, as many ranks in
    every set given as a list."""
    import torch

    def inputs(entry, where: str) -> dict:
        if not isinstance(entry, dict) or not entry:
            raise MakerError(f"{maker}: {where} is not a dict of inputs")
        unknown = sorted(set(entry) - set(schema.inputs))
        if unknown:
            raise MakerError(f"{maker}: {where} gives {unknown}, not inputs of {schema.name}")
        if not all(isinstance(t, torch.Tensor) for t in entry.values()):
            raise MakerError(f"{maker}: {where} holds a value that is no tensor")
        return {name: tensor.detach().cpu() for name, tensor in entry.items()}

    sets, ranks = [], set()
    for index, entry in enumerate(made):
        where = f"{workload.case_id} set {index}"
        if isinstance(entry, (list, tuple)):
            if not entry:
                raise MakerError(f"{maker}: {where} holds no rank's inputs")
            ranks.add(len(entry))
            sets.append([inputs(e, f"{where} rank {rank}") for rank, e in enumerate(entry)])
        else:
            sets.append(inputs(entry, where))
    if len(ranks) > 1:
        raise MakerError(
            f"{maker}: {workload.case_id}'s sets hold inputs for {sorted(ranks)} ranks; one count"
        )
    return sets


def made(schema: Schema, maker: str, aklr_root: Path, sets: int = SETS) -> tuple[dict, list[str]]:
    """{"inputs": {case id: [set, ...]}, "source": {case id: how}, "maker": maker} from the op's own maker, called once
    a workload as `function(schema, workload, sets)`, and the workloads it made nothing for."""
    function = load_maker(maker, aklr_root)
    out, source, missing = {}, {}, []
    for workload in schema.workloads:
        result = list(function(schema, workload, sets) or [])
        if not result:
            missing.append(f"{workload.case_id}: {maker} made no inputs")
            continue
        out[workload.case_id] = _checked(schema, workload, result, maker)
        per_rank = [len(s) for s in out[workload.case_id] if isinstance(s, list)]
        source[workload.case_id] = f"{len(result)} sets from `{maker}`" + (
            f", each rank's own of {per_rank[0]} ranks" if per_rank else ""
        )
    return {"inputs": out, "source": source, "maker": maker}, missing


def brief(payload: dict) -> str:
    """The brief's section: what the times are taken on, and what the delivery is judged on."""
    if payload.get("maker"):
        title, about = (
            "## The inputs the times are taken on",
            "The bench and profile calls do not use the contract's draw: each workload is timed on serving's own "
            f"inputs, made by the op's own maker (`{payload['maker']}`), a few sets, each its own case "
            "(`<workload>#served<i>`), the aggregate their sum. On an op of several ranks each rank is timed on its "
            "own inputs of a set, and a case's time is the slowest rank's.",
        )
    else:
        title, about = (
            "## The routes the times are taken on",
            "The bench, profile and stress calls do not use the contract's uniform routes: each workload is timed "
            "on serving's own routes, a few sets, each its own case (`<workload>#served<i>`), the aggregate their "
            "sum. A served call reads far fewer distinct experts than the uniform draw, each with more rows, and "
            "the sets are uneven (one expert can take most of a set's routes): a kernel that balances work over "
            "the experts it is handed, not over all of them, wins here.",
        )
    lines = [
        "",
        title,
        "",
        about,
        "",
        "| workload | sets |",
        "|---|---|",
        *(f"| `{case}` | {how} |" for case, how in payload["source"].items()),
        "",
        "Correctness is AKLR's validate on the contract's draw, as before, and on every served set the candidate's "
        "outputs, and the inputs it writes, against the starting kernel's, on every rank (the served cases' "
        "`accuracy:` lines, relative L2 within the driver's bound).",
        "",
        "The score is on served inputs; the delivery is judged on the contract's: after the loop, `python -m aklr "
        "validate` on the kept kernel must pass the serving bar on the contract's draw too, and `fuse_kernel opcheck` "
        "on serving's inputs must find it right and faster. A kernel that only wins on the served sets is not "
        "delivered.",
    ]
    return "\n".join(lines) + "\n"

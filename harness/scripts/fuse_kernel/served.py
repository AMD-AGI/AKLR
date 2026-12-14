"""What AKLR answered in a serving run, from the lines AKLR_TRACE=all logs: one per distinct call of a route
(`[aklr plugin] ... target=... route=... result=served|fallback reason=...`) and of an op
(`[aklr op] contract=... scenario=... point=axis=value,... result=... kernel=... reason=...`).

A fused kernel that the server never calls saves nothing: before a chain is fused, and again after, its route and
its op's points have to read `served` at the row counts the serving point runs. A route that is absent from the
log was never called (or not installed for this framework version: the `aklr hooks` line names those).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_FIELD = re.compile(r"(\w+)=(\S+)")
# A served point stored under this speedup is named for a check on serving's own inputs before its gain counts: the
# contract draws its inputs alike for every point, serving does not (a MoE's routes: 16 rows of top-4 over 128
# experts read about 50 on the contract's uniform draw, 29 a layer in MiniMax-M3.1-Flash's serving), and the
# framework's path gains more from what serving leaves out than a kernel timed at its threshold may.
THIN = 1.15
_VAR = ("n_tokens", "n_requests", "n_rows", "batch", "m")  # the axis a point varies along, first present


@dataclass
class Route:
    target: str
    route: str
    results: dict[str, int] = field(
        default_factory=dict
    )  # "served" or the fallback reason -> processes that logged it


@dataclass
class Op:
    contract: str
    scenario: str
    axis: str  # the varying axis the points are listed by
    points: dict[str, set[int]] = field(
        default_factory=dict
    )  # "served" or the fallback reason -> values of `axis`
    kernels: set[str] = field(default_factory=set)
    # results logged with no point (`point=-`: the dispatcher declined before keying one, as not_measured, a contract
    # whose committed files carry no measurement): reason -> processes that logged it
    unpointed: dict[str, int] = field(default_factory=dict)


def parse(lines) -> tuple[list[Route], list[Op], list[str]]:
    """Routes, ops and the targets outside their version policy named by `aklr hooks` lines."""
    routes: dict[tuple[str, str], Route] = {}
    ops: dict[tuple[str, str], Op] = {}
    seen: dict[tuple, set[str]] = defaultdict(set)
    unhooked: list[str] = []
    for line in lines:
        fields = dict(_FIELD.findall(line))
        if "[aklr plugin]" in line and "target" in fields:
            key = (fields["target"], fields.get("route", "-"))
            result = fields["result"] if fields["result"] == "served" else fields.get("reason", "fallback")
            pid = fields.get("pid", "")
            if pid not in seen[key, result]:
                seen[key, result].add(pid)
                route = routes.setdefault(key, Route(*key))
                route.results[result] = route.results.get(result, 0) + 1
        elif "[aklr op]" in line and "contract" in fields:
            point = dict(p.split("=", 1) for p in fields.get("point", "").split(",") if "=" in p)
            axis = next((a for a in _VAR if a in point), next(iter(point), ""))
            key = (fields["contract"], fields.get("scenario", "-"))
            op = ops.setdefault(key, Op(*key, axis))
            result = fields["result"] if fields["result"] == "served" else fields.get("reason", "fallback")
            if point.get(op.axis, "").lstrip("-").isdigit():
                op.points.setdefault(result, set()).add(int(point[op.axis]))
            elif fields.get("pid", "") not in seen[key, "unpointed", result]:
                seen[key, "unpointed", result].add(fields.get("pid", ""))
                op.unpointed[result] = op.unpointed.get(result, 0) + 1
            if fields.get("kernel", "-") != "-":
                op.kernels.add(fields["kernel"].split(":")[0])
        elif "aklr hooks" in line and "; not " in line:
            names = line.split("; not ", 1)[1].split(", outside")[0]
            unhooked += [n for n in names.split(", ") if n not in unhooked]
    return list(routes.values()), list(ops.values()), unhooked


def provider_importable() -> bool | None:
    """Whether this Python's AITER carries aiter.plugin, the entry point AKLR's AITER provider ops attach through
    (None when AITER itself is not importable here: run it in the serving image)."""
    import importlib.util

    try:
        if importlib.util.find_spec("aiter") is None:
            return None
        return importlib.util.find_spec("aiter.plugin") is not None
    except (ImportError, ValueError):
        return None


def diagnose(lines, provider: bool | None = None) -> list[str]:
    """Why a run shows little or nothing of AKLR, from its AKLR_TRACE=all lines: what the routes and ops logged,
    and, with no op line at all, where the provider ops went. `provider` is `provider_importable()` in the serving
    image (None: unknown)."""
    routes, ops, _ = parse(lines)
    if not routes and not ops:
        return [
            "no [aklr plugin] or [aklr op] line: the server ran without AKLR_TRACE=all, or with AKLR off "
            "(AKLR_DISABLE=1): nothing here says what AKLR answered"
        ]
    served_routes = sum(1 for r in routes if "served" in r.results)
    reasons: dict[str, int] = defaultdict(int)
    for r in routes:
        for result in r.results:
            if result != "served":
                reasons[result] += 1
    out = [
        f"{len(routes)} plugin routes logged, {served_routes} of them served"
        + (
            " (fallbacks: "
            + ", ".join(f"{k} x{n}" for k, n in sorted(reasons.items(), key=lambda kv: -kv[1]))
            + ")"
            if reasons
            else ""
        )
        + f"; {len(ops)} ops logged, {sum(1 for o in ops if 'served' in o.points)} of them served at some point"
    ]
    if not ops:
        out.append(
            "no [aklr op] line: AKLR answered no op call, so a census of this log is empty and every framework "
            "kernel reads as a new op"
        )
        if provider is False:
            out.append(
                "  the serving image's AITER has no aiter.plugin: AKLR's AITER provider ops (fused_moe, gemm, "
                'rmsnorm, quantization) cannot attach. A recipe without an "aiter" key serves the image\'s AITER; '
                'with "aiter": "stack" it installs AKLR\'s stack, which has the entry point, and the kernels '
                "those ops know read as coverage (a missing workload or scenario), not new ops. That changes the "
                "baseline: measure both arms on it"
            )
        elif provider is None:
            out.append(
                "  check that the serving image's AITER has aiter.plugin (python3 -c 'import aiter.plugin' in "
                "the image): without it AKLR's AITER provider ops cannot attach"
            )
    return out


def spans(values) -> str:
    """Sorted integers as a short list: 1 2 8 16-48/8 (a run with a constant step is first-last/step)."""
    values = sorted(values)
    out, i = [], 0
    while i < len(values):
        j = i + 1
        if j < len(values):
            step = values[j] - values[i]
            while j + 1 < len(values) and values[j + 1] - values[j] == step:
                j += 1
            if j - i >= 2:
                out.append(f"{values[i]}-{values[j]}" + (f"/{step}" if step != 1 else ""))
                i = j + 1
                continue
        out.append(str(values[i]))
        i += 1
    return " ".join(out)


def points(lines) -> dict[tuple[str, str, str], dict]:
    """{(contract, scenario, value of the point's varying axis): {"axis", "point" (every axis), "results"
    {result: count}, "kernels" {kernel hash of a served line}}} of every op point the log traces."""
    found: dict[tuple[str, str, str], dict] = {}
    for line in lines:
        if "[aklr op]" not in line or "contract" not in line:
            continue
        fields = dict(_FIELD.findall(line))
        point = dict(p.split("=", 1) for p in fields.get("point", "").split(",") if "=" in p)
        axis = next((a for a in _VAR if a in point), next(iter(point), ""))
        entry = found.setdefault(
            (fields["contract"], fields.get("scenario", "-"), point.get(axis, "?")),
            {"axis": axis, "point": point, "results": {}, "kernels": set()},
        )
        result = fields["result"] if fields["result"] == "served" else fields.get("reason", "fallback")
        entry["results"][result] = entry["results"].get(result, 0) + 1
        kernel = fields.get("kernel", "-").split(":")
        if len(kernel) == 3:
            entry["kernels"].add(kernel[2])
    return found


def listings(tree: Path, scenario: str, cache: dict, measured: Path | None = None) -> list[dict]:
    """The kernel files of `scenario` under `tree`: {"path", "hash" (the kernel hash a served line names),
    "workloads" [(axes, speedup)]}, each read from `measured` where a file of the same relative path is there (the
    server's AKLR_MEASURED_DIR overlay). Read once per scenario."""
    from .gaps import kernel_hash

    if scenario not in cache:
        cache[scenario] = []
        for path in sorted(tree.glob(f"aklr/plugins/**/impls/*/{scenario}/*.json")):
            try:
                rel = path.relative_to(tree)
                overlay = measured / rel if measured is not None else None
                schema = json.loads(
                    (overlay if overlay is not None and overlay.is_file() else path).read_text()
                )
                cache[scenario].append(
                    {
                        "path": str(path.relative_to(tree)),
                        "hash": kernel_hash(schema),
                        "workloads": [
                            (w.get("axes", {}), w.get("speedup")) for w in schema.get("workloads", [])
                        ],
                    }
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return cache[scenario]


def which(lines, tree: Path, measured: Path | None = None) -> list[str]:
    """Per op point the log traces: the file that served it (matched by the served line's kernel hash, not its
    label: a label names the first scenario that built the same kernel) and every file of the scenario that lists
    the point's value, with its stored speedup and the axes it was measured at where they differ from the served
    point's (a speedup stored at other keys or lengths wins dispatch where it may be slower)."""
    out, cache, quiet = [], {}, {}
    for (contract, scenario, value), entry in sorted(
        points(lines).items(), key=lambda kv: (kv[0][0], kv[0][1], int(kv[0][2]) if kv[0][2].isdigit() else 0)
    ):
        axis, point = entry["axis"], entry["point"]
        results = ", ".join(f"{k} x{n}" for k, n in sorted(entry["results"].items()))
        if (
            scenario == "-"
        ):  # declined before keying a point (not_measured): its contract's files, by scenario dir
            name = contract.split("@")[0]
            found = sorted(tree.glob(f"aklr/plugins/**/impls/*/{name}_*/*.json"))
            out.append(
                f"{contract}  -  no point: {results}; its committed files: "
                + (", ".join(f"{f.parent.name}/{f.name}" for f in found[:3]) if found else "none in the tree")
                + (f" and {len(found) - 3} more" if len(found) > 3 else "")
            )
            continue
        files = listings(tree, scenario, cache, measured)
        lists = any(str(axes.get(axis)) == value for f in files for axes, _ in f["workloads"])
        if not entry["kernels"] and not lists:  # a point nothing lists: one line per scenario, below
            quiet.setdefault((contract, scenario, axis, results), []).append(value)
            continue
        out.append(f"{contract}  {scenario}  {axis}={value}: {results}")
        for kernel in sorted(entry["kernels"]):
            serving = [f["path"].rsplit("/", 1)[1] for f in files if f["hash"] == kernel]
            out.append(
                f"    served by kernel {kernel}: {', '.join(serving) or 'no file of this scenario in the tree'}"
            )
        for f in files:
            for axes, speedup in f["workloads"]:
                if str(axes.get(axis)) != value:
                    continue
                other = {a: v for a, v in axes.items() if a != axis and a in point and str(v) != point[a]}
                note = (
                    " measured at " + ", ".join(f"{a}={v} (served {point[a]})" for a, v in other.items())
                    if other
                    else ""
                )
                mark = "*" if f["hash"] in entry["kernels"] else " "
                if mark == "*" and speedup is not None and speedup < THIN:
                    note += f"; (!) under {THIN}x: check it on serving's inputs (opcheck --inputs) before its gain counts"
                out.append(
                    f"   {mark}lists it: {f['path'].rsplit('/', 1)[1]} (kernel {f['hash']}) speedup "
                    f"{speedup if speedup is not None else 'unmeasured'}{note}"
                )
    for (contract, scenario, axis, results), values in sorted(quiet.items()):
        numbers = [int(v) for v in values if v.lstrip("-").isdigit()]
        shown = spans(numbers) if len(numbers) == len(values) else " ".join(values)
        out.append(f"{contract}  {scenario}  {axis} {shown}: {results} each, and no file lists them")
    return out

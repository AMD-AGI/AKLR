# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Where each problem of a capture stands at its point, from the capture's own evidence: whether its op is within
reach, what it waits for, and the GPU time behind each lane with every kernel counted once.

  reachable         an add_rows or new_variant problem this point's stack can reach: a route of its contract's package
                    targets a function the shape pass's call stacks pass through, or the provider its contract lives
                    in is importable in the served image (capture.json `providers`); and every scalar its missing rows
                    need is known. A candidate, not a dispatch: reachable is not served (the capture shows no AKLR
                    serving and claims none), and whether it can be handed on without a person is handoff.py's to say.
  provider_limited  an add_rows or new_variant problem whose contract lives in a provider (aklr/plugins/<lib>/provider,
                    imported as <lib>.plugin) the served image does not have
  evidence_short    no_data or needs_evidence; or an add_rows or new_variant problem whose path, provider or scalars
                    the capture did not show (each such fact is unknown, never guessed)
  by_hand           manual, no_rule, no_contract, ambiguous
  covered           covered, not_a_problem

A missing row's scalars are the values the op's launches, or else the router's or the op's recorded calls, give an
argument of the same name, one value across them; the schema's other rows are other points' and are no evidence for this one.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

LANES = ("reachable", "provider_limited", "evidence_short", "by_hand", "covered")
LANE_OF = {
    "needs_evidence": "evidence_short",
    "no_data": "evidence_short",
    "ambiguous": "by_hand",
    "no_contract": "by_hand",
    "no_rule": "by_hand",
    "manual": "by_hand",
    "covered": "covered",
    "not_a_problem": "covered",
}
ROUTE = re.compile(r"@\w+_route\(\s*[\"']([\w.]+)[\"']")


def package_of(schema_file: str) -> str | None:
    """The plugin package a schema's impls belong to: the directory above its `impls`."""
    parts = Path(schema_file).parts
    return str(Path(*parts[: parts.index("impls")])) if "impls" in parts else None


def provider_of(schema_file: str) -> str | None:
    """The module a provider's schemas are served through: aklr/plugins/<lib>/provider/... -> <lib>.plugin."""
    parts = Path(schema_file).parts
    return (
        f"{parts[2]}.plugin"
        if len(parts) > 3 and parts[:2] == ("aklr", "plugins") and parts[3] == "provider"
        else None
    )


def routes(aklr: Path, package: str) -> list[str]:
    """The functions the package's routes replace, as their decorators name them."""
    found = []
    for f in sorted((aklr / package).glob("*.py")):
        found += ROUTE.findall(f.read_text(errors="replace"))
    return found


def on_path(target: str, frames: set[str]) -> str | None:
    """The captured frame a route's target function shows in (its module's file, its function), else None."""
    parts = target.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module, function = "/".join(parts[:cut]) + ".py(", parts[-1]
        hit = next((f for f in sorted(frames) if module in f and f.endswith(f"): {function}")), None)
        if hit:
            return hit
    return None


def contract_files(schemas: list[dict]) -> dict[str, list[str]]:
    out = defaultdict(list)
    for s in schemas:
        out[s["contract"]].append(s["file"])
    return out


def scalars(problem: dict, aklr: Path, calls: dict) -> dict:
    """The scalars the problem's schema rows carry, each with this capture's value or unknown."""
    names = set()
    for f in problem.get("schema_files") or []:
        for w in json.loads((aklr / f).read_text()).get("workloads", []):
            names |= set(w.get("scalars") or {})
    out = {}
    for name in sorted(names):
        if values := set((problem.get("scalars") or {}).get(name, ())):
            docs = ["the op's recorded arguments"]
        else:
            docs = []
        for function in () if values else calls.values():
            for rows in function.values():
                for c in rows:
                    for k, v in c["args"].items():
                        if k.split(".")[-1] == name and isinstance(v, (bool, int, float, str)):
                            values.add(v)
                            docs.append(c["_doc"])
        out[name] = (
            {"value": values.pop(), "evidence": sorted(set(docs))[:3]}
            if len(values) == 1
            else {
                "value": None,
                "why": "no recorded call gives it" if not values else f"calls give {sorted(values)}",
            }
        )
    return out


def place(
    problem: dict, aklr: Path, files: dict, frames: set[str] | None, providers: dict, calls: dict
) -> dict:
    """The problem's lane and why, with the evidence for its path and its rows' scalars."""
    status = problem["status"]
    if status not in ("add_rows", "new_variant"):
        return {"lane": LANE_OF[status], "why": []}
    # facts its schema fixes that the capture did not show: to confirm by hand, not a reason to wait
    confirm = sorted(problem.get("unverified") or {})
    schema_files = problem.get("schema_files") or files.get(problem["contract"], [])
    path = {"provider": None, "provider_available": None, "routes": {}}
    for f in schema_files:
        if provider := provider_of(f):
            path["provider"] = provider
            path["provider_available"] = providers.get(provider)
        elif package := package_of(f):
            for target in routes(aklr, package):
                path["routes"][target] = None if frames is None else on_path(target, frames)
    rows = scalars(problem, aklr, calls) if status == "add_rows" else {}
    why = []
    if path["provider"]:
        if path["provider_available"] is False:
            why = [f"the served image has no {path['provider']}"]
            return {"lane": "provider_limited", "why": why, "confirm": confirm, "path": path, "scalars": rows}
        if path["provider_available"] is None:
            why.append(f"whether the served image has {path['provider']} is not recorded")
    elif not path["routes"]:
        why.append("no route of its contract's package is known")
    elif frames is None:
        why.append("the capture has no call stacks to find its routes' targets in")
    elif not any(path["routes"].values()):
        why.append("no target of its routes is on the captured call paths")
    why += [f"scalar {k}: unknown ({v['why']})" for k, v in rows.items() if v["value"] is None]
    lane = "evidence_short" if why else "reachable"
    return {"lane": lane, "why": why, "confirm": confirm, "path": path, "scalars": rows}


def kernels(problem: dict) -> dict[tuple[str, str], float]:
    """The problem's kernels (its own and its shared parts), each by name and phase with its share of all time."""
    return {
        (k["kernel"], k["phase"]): k["share_of_all"]
        for k in (problem.get("kernels") or []) + (problem.get("parts") or [])
    }


def summary(problems: list[dict], placed: list[dict]) -> dict:
    """Each lane's count and its kernels' share, each kernel counted once in a lane (`share`) and once over all
    lanes, in the first lane of LANES that holds it (`share_first`)."""
    out = {lane: {"problems": 0, "share": 0.0, "share_first": 0.0} for lane in LANES}
    seen: dict[str, dict] = {lane: {} for lane in LANES}
    for p, x in zip(problems, placed):
        out[x["lane"]]["problems"] += 1
        seen[x["lane"]] |= kernels(p)
    taken = set()
    for lane in LANES:
        out[lane]["share"] = round(sum(seen[lane].values()), 6)
        fresh = {k: v for k, v in seen[lane].items() if k not in taken}
        out[lane]["share_first"] = round(sum(fresh.values()), 6)
        taken |= set(fresh)
    return out


def frames_of(traces: list[str]) -> set[str] | None:
    """The Python frames of the shape pass's windows (with_stack), or None where none recorded any."""
    from op_census import trace as census_trace

    found = set()
    for t in traces:
        found |= {e["name"] for e in census_trace.load_events(t) if e.get("cat") == "python_function"}
    return found or None


def place_run(run: Path, aklr: Path) -> dict:
    """The lanes of a run's problems (problems/lanes.json) and their summary: from its problems, its capture.json's
    providers, its shape windows' first traces (their stacks) and its recorded calls."""
    from op_census import coverage
    from op_census import problems as census_problems

    plist = json.loads((run / "problems" / "problems.json").read_text())["problems"]
    capture = json.loads((run / "capture.json").read_text()) if (run / "capture.json").is_file() else {}
    traces = [
        str(fs[0])
        for w in sorted((run / "shape" / "traces").glob("w*"))
        if (fs := sorted(f for f in w.iterdir() if f.name.endswith((".json", ".json.gz"))))
    ]
    calls_dir = run / "shape" / "calls"
    calls = census_problems.load_calls([str(calls_dir)] if calls_dir.is_dir() else [])
    files = contract_files(coverage.schemas(aklr))
    frames = frames_of(traces)
    placed = [place(p, aklr, files, frames, capture.get("providers") or {}, calls) for p in plist]
    rows = [
        {"problem": i, "status": p["status"], "contract": p.get("contract"), **x}
        | (
            {
                "rows": [
                    {"axes": w, "scalars": {k: v["value"] for k, v in x["scalars"].items()}}
                    for w in p.get("missing_workloads") or []
                ]
            }
            if x.get("scalars") is not None and p["status"] == "add_rows"
            else {}
        )
        for i, (p, x) in enumerate(zip(plist, placed), 1)
    ]
    (run / "problems" / "lanes.json").write_text(json.dumps(rows, indent=1, default=str))
    return summary(plist, placed)

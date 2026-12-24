# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a set-problems run captured, checked, and the problems set from it, on the CPU.

A run's directory (the pod's capture writes it):

  plan.json              the plan it ran
  timing/point.json      the timing pass, a census point: traces/w<N>/ one trace a rank, client.json its client's run
  shape/traces/w<N>/     the shape pass's windows (record_shapes; with_stack in one at least)
  shape/calls/           its fk-calls/1 documents

analyse parses the timing point into its census, checks the capture, sets the problems from the census, the shape
windows' first rank and the calls against the checkout, and writes result.json: what the issue's comment reports.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from op_census import cli as census_cli  # noqa: E402
from op_census import coverage as census_coverage  # noqa: E402
from op_census import problems as census_problems  # noqa: E402
from op_census import trace as census_trace  # noqa: E402

from . import handoff, lanes  # noqa: E402

# A problem's class, for the one who takes it on: work to do, a decision to make by hand, evidence to gather first.
CLASSES = {
    "add_rows": "actionable",
    "new_variant": "actionable",
    "ambiguous": "manual",
    "no_contract": "manual",
    "no_rule": "manual",
    "manual": "manual",
    "needs_evidence": "evidence",
    "no_data": "evidence",
    "covered": "covered",
    "not_a_problem": "covered",
}
# A census is trusted where its checks hold (op-census skill): these bound them.
LIMITS = {
    "unmatched_share": 0.01,
    "no_step_share": 0.05,
    "graph_launches_without_kernels": 0.01,
    "steps_after_last_record_share": 0.05,
}


def windows(root: Path) -> dict[str, list[Path]]:
    """A pass's windows, each its traces in name order (the first is rank 0's)."""
    return {
        w.name: sorted(f for f in w.iterdir() if f.name.endswith((".json", ".json.gz")))
        for w in sorted((root / "traces").glob("w*"))
        if w.is_dir()
    }


def check(name: str, ok: bool, value, want: str, warn: bool = False) -> dict:
    return {
        "name": name,
        "status": "pass" if ok else "warn" if warn else "fail",
        "value": value,
        "want": want,
    }


def shape_content(path: Path) -> dict:
    """What a shape window's trace recorded: ops with input dims, and Python frames (its stack)."""
    events = census_trace.load_events(str(path))
    dims = sum(1 for e in events if e.get("cat") == "cpu_op" and (e.get("args") or {}).get("Input Dims"))
    frames = sum(1 for e in events if e.get("cat") == "python_function")
    return {"ops_with_dims": dims, "python_frames": frames}


def checks(run: Path, plan: dict, census: dict) -> list[dict]:
    gpus = plan["point"]["gpus"]
    timing, shape = windows(run / "timing"), windows(run / "shape")
    out = [
        check("timing windows", bool(timing), len(timing), "≥ 1"),
        check(
            "timing ranks",
            bool(timing) and all(len(fs) == gpus for fs in timing.values()),
            {w: len(fs) for w, fs in timing.items()},
            f"{gpus} traces a window",
        ),
    ]
    c = census["checks"]
    out += [check(k, c[k] <= limit, c[k], f"≤ {limit}") for k, limit in LIMITS.items()]
    out.append(
        check(
            "decode steps with GPU work",
            not c["steps_without_gpu_work"].get("decode"),
            c["steps_without_gpu_work"],
            "none without",
        )
    )
    out.append(
        check("decode phase", "decode" in census["phases"], sorted(census["phases"]), "a decode phase")
    )
    seen = {w: shape_content(fs[0]) for w, fs in shape.items() if fs}
    out += [
        check("shape windows", bool(seen), len(seen), "≥ 1"),
        check("shape dims", any(s["ops_with_dims"] for s in seen.values()), seen, "ops with input dims"),
        check(
            "shape stacks",
            any(s["python_frames"] for s in seen.values()),
            seen,
            "Python frames in one window",
            warn=True,
        ),
    ]
    calls = sorted(p.name for p in (run / "shape" / "calls").glob("*.calls.json"))
    out.append(check("calls", bool(calls), calls, "fk-calls documents", warn=True))
    client = run / "timing" / "client.json"
    if client.is_file():
        done = json.loads(client.read_text())
        want = max(
            plan["workload"]["num_prompts_per_conc"] * plan["concurrency"],
            plan["workload"]["min_num_prompts"],
        )
        out.append(
            check(
                "client completed", done.get("completed") == want, done.get("completed"), f"{want} requests"
            )
        )
    else:
        out.append(check("client completed", False, None, "timing/client.json", warn=True))
    return out


def summary(census: dict, plist: list[dict]) -> dict:
    phases = {
        ph: {k: v[k] for k in ("share_of_all", "steps", "bs_median", "us_per_step")}
        for ph, v in census["phases"].items()
    }
    by_class = Counter()
    share = Counter()
    for p in plist:
        by_class[CLASSES[p["status"]]] += 1
        share[CLASSES[p["status"]]] += p["share"]
    return {
        "phases": phases,
        "problems": dict(Counter(p["status"] for p in plist)),
        "classes": dict(by_class),
        "class_share": {k: round(v, 6) for k, v in share.items()},
    }


def analyse(run: Path, aklr: Path, jobs: int = 16, cover: float = 0.9) -> dict:
    """Census, checks, problems and result.json of a run's directory."""
    plan = json.loads((run / "plan.json").read_text())
    if not census_coverage.schemas(aklr):  # every kernel would read as one no contract covers
        raise ValueError(f"{aklr} holds no AKLR schemas: name an AKLR checkout's root")
    census_path = census_cli.parse_point(run / "timing", jobs)
    census = json.loads(census_path.read_text())
    out = run / "problems"
    shape = [str(fs[0]) for fs in windows(run / "shape").values() if fs]
    calls = [str(run / "shape" / "calls")] if (run / "shape" / "calls").is_dir() else []
    notes = [
        f"point {plan['point']['key']}, workload {plan['workload']['id']} at c{plan['concurrency']}, AKLR {plan['mode']}"
    ]
    census_problems.run(census_path, shape, calls, aklr, out, cover, notes)
    plist = json.loads((out / "problems.json").read_text())["problems"]
    placed = lanes.place_run(run, aklr)
    try:  # the consumer's view (handoff.py): its rules are the checkout's own
        handed = handoff.hand_off_run(run, aklr)
        handed = {k: handed[k] for k in ("submittable_without_manual",)} | {
            "reachable_candidates": [r["problem"] for r in handed["reachable_candidates"]]
        }
    except Exception as error:  # noqa: BLE001 -- the census and problems stand without it
        handed = {"error": f"{type(error).__name__}: {error}"[:500]}
    found = checks(run, plan, census)
    result = {
        "schema": "set-problems-result/1",
        "plan": plan,
        "checks": found,
        "complete": not any(c["status"] == "fail" for c in found),
        "census": summary(census, plist),
        "lanes": placed,
        "handoff": handed,
        "client": json.loads((run / "timing" / "client.json").read_text())
        if (run / "timing" / "client.json").is_file()
        else None,
        "files": sorted(
            str(p.relative_to(run)) for p in run.rglob("*") if p.is_file() and "traces" not in p.parts
        ),
    }
    (run / "result.json").write_text(json.dumps(result, indent=1))
    return result

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""problem_setting: a set-problems request, from an issue's words to the problems a trusted serving point sets.

plan      an issue's title and body -> plan.json: the trusted point, workload and concurrency it names, or why none
task      plan.json and the issue -> run_on_safe's inputs for the GPU work
manifest  the point's weights -> their revision's files, as the hub lists them (weights.manifest)
weights   a manifest and trusted roots -> where the weights are and the evidence they are its files (weights.resolve)
capture   plan.json, on the point's GPUs -> the run's directory: its timing and shape passes (capture.py)
analyse   a run's directory (plan.json, timing/, shape/) -> census, checks, problems and result.json
lanes     a run's problems -> where each stands at its point (problems/lanes.json, lanes.py), result.json's lanes
handoff   a run's reachable candidates -> as a consumer would take them (problems/handoff.json, handoff.py)
comment   result.json and problems.json -> the issue's comment
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _plan(a) -> int:
    from . import request

    issue = json.loads(Path(a.issue).read_text())
    plan = request.resolve(f"{issue.get('title', '')}\n{issue.get('body', '')}")
    Path(a.out).write_text(json.dumps(plan, indent=1))
    print(f"{a.out}: {plan['status']}" + (f" ({plan['why']})" if plan["why"] else f" {plan['point']['key']}"))
    return 0


def _task(a) -> int:
    from . import task

    inputs = task.task(
        json.loads(Path(a.plan).read_text()), a.issue, a.request_run_id, a.workspace, a.minutes
    )
    Path(a.out).write_text(json.dumps(inputs, indent=1))
    print(f"{a.out}: {inputs['task']} {json.loads(inputs['payload'])['targets'][0]}")
    return 0


def _manifest(a) -> int:
    from . import weights

    w = json.loads(Path(a.plan).read_text())["point"]["weights"]
    m = weights.manifest(w["repo"], w.get("revision"), os.environ.get("HF_TOKEN"))
    Path(a.out).write_text(json.dumps(m, indent=1))
    print(f"{a.out}: {len(m['files'])} files, {sum(f['size'] for f in m['files'])} bytes")
    return 0


def _weights(a) -> int:
    from . import weights

    path, evidence = weights.resolve(a.root, json.loads(Path(a.manifest).read_text()), a.check)
    Path(a.out).write_text(json.dumps(evidence, indent=1))
    print(
        f"{a.out}: {evidence['repo']}@{evidence['revision'][:12]} "
        + (f"at {path}, {a.check}" if path else "not found")
    )
    return 0 if path else 1


def _analyse(a) -> int:
    from . import analyse

    result = analyse.analyse(Path(a.run), Path(a.aklr), a.jobs, a.cover)
    print(
        f"{a.run}/result.json: {'complete' if result['complete'] else 'incomplete'}, {result['census']['classes']}"
    )
    return 0


def _lanes(a) -> int:
    from . import lanes

    run = Path(a.run)
    placed = lanes.place_run(run, Path(a.aklr))
    result = run / "result.json"
    if result.is_file():
        result.write_text(json.dumps(json.loads(result.read_text()) | {"lanes": placed}, indent=1))
    print(f"{run}/problems/lanes.json: " + ", ".join(f"{k} {v['problems']}" for k, v in placed.items()))
    return 0


def _handoff(a) -> int:
    from . import handoff

    out = handoff.hand_off_run(Path(a.run), Path(a.aklr))
    print(
        f"{a.run}/problems/handoff.json: {len(out['reachable_candidates'])} reachable candidates, "
        f"submittable without manual {out['submittable_without_manual']}"
    )
    return 0


def _comment(a) -> int:
    from . import comment

    run = Path(a.run)
    result = json.loads((run / "result.json").read_text())
    plist = json.loads((run / "problems" / "problems.json").read_text())["problems"]
    links = dict(link.split("=", 1) for link in a.link)
    capture = json.loads((run / "capture.json").read_text()) if (run / "capture.json").is_file() else None
    lanes = run / "problems" / "lanes.json"
    lanes = json.loads(lanes.read_text()) if lanes.is_file() else None
    handed = run / "problems" / "handoff.json"
    handed = json.loads(handed.read_text()) if handed.is_file() else None
    Path(a.out).write_text(comment.comment(result, plist, links, capture, lanes, handed))
    print(f"{a.out}: {Path(a.out).stat().st_size} bytes")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="problem_setting", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--issue", required=True, help="the issue as JSON: its title and body")
    p.add_argument("--out", required=True)
    p.set_defaults(fn=_plan)
    t = sub.add_parser("task")
    t.add_argument("--plan", required=True)
    t.add_argument("--issue", type=int, required=True)
    t.add_argument("--request-run-id", required=True, help="Shepherd's accepted request run")
    t.add_argument("--workspace", required=True, help="the SaFE workspace")
    t.add_argument("--minutes", type=int, default=300)
    t.add_argument("--out", required=True)
    t.set_defaults(fn=_task)
    m = sub.add_parser("manifest")
    m.add_argument("--plan", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=_manifest)
    w = sub.add_parser("weights")
    w.add_argument("--manifest", required=True)
    w.add_argument("--root", action="append", required=True, help="hub:<dir> or dir:<dir>, repeated")
    w.add_argument("--check", choices=("records", "content"), default="content")
    w.add_argument("--out", required=True)
    w.set_defaults(fn=_weights)
    sub.add_parser("capture", add_help=False).set_defaults(fn=None)
    n = sub.add_parser("analyse")
    n.add_argument("run", help="the run's directory: plan.json, timing/, shape/")
    n.add_argument("--aklr", required=True, help="an AKLR checkout: its schemas are the coverage")
    n.add_argument("--jobs", type=int, default=16)
    n.add_argument("--cover", type=float, default=0.9)
    n.set_defaults(fn=_analyse)
    ln = sub.add_parser("lanes")
    ln.add_argument("run", help="a run's directory with problems/problems.json")
    ln.add_argument("--aklr", required=True, help="the AKLR checkout the problems were set against")
    ln.set_defaults(fn=_lanes)
    h = sub.add_parser("handoff")
    h.add_argument("run", help="a run's directory with problems/lanes.json")
    h.add_argument("--aklr", required=True, help="the AKLR checkout whose rules check the changes")
    h.set_defaults(fn=_handoff)
    c = sub.add_parser("comment")
    c.add_argument("run")
    c.add_argument("--link", action="append", default=[], help="name=url, repeated: run, gpu job, evidence")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=_comment)
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["capture"]:  # its own arguments (capture.py)
        from . import capture

        return capture.main(argv[1:])
    a = ap.parse_args(argv)
    return a.fn(a)

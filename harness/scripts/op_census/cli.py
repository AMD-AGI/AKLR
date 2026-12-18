# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""op_census: every GPU kernel a served point runs, by phase and operator class, and the AKLR problems they set.

parse     a point's profiler windows (point.json, traces/w*/ with one trace a rank) -> census.json: steps, phases,
          operator classes, every kernel with its calls a step and share of its phase.
report    census.json files -> Markdown tables.
problems  a census, a shape pass's traces and an AKLR checkout -> candidate problems: each hot kernel tied to the
          op that launched it (dims, dtypes, call site), the AKLR schema that would serve it, and what is missing.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def _analyse_file(path: str):
    from . import trace

    return trace.analyse(trace.load_events(path), path)


def parse_point(run: Path, jobs: int) -> Path:
    """A point's windows -> its census.json (written in the point's directory)."""
    from concurrent.futures import ProcessPoolExecutor

    from . import census

    point = json.loads((run / "point.json").read_text())
    layout = []
    for wdir in sorted((run / "traces").glob("w*")):
        files = sorted(str(f) for f in wdir.iterdir() if re.search(r"\.json(\.gz)?$", f.name))
        layout.append((wdir.name, files))
    # One rank's trace of one window per process: a TP8 point has 64 of them, hours in one process.
    with ProcessPoolExecutor(max_workers=max(1, jobs)) as pool:
        done = dict(
            zip(
                [f for _, fs in layout for f in fs],
                pool.map(_analyse_file, [f for _, fs in layout for f in fs]),
            )
        )
    windows = [(name, [done[f] for f in files]) for name, files in layout]
    meta = {k: point.get(k) for k in ("id", "config_key", "variant", "acceptance_length", "gpus")}
    dev = run / "deviations.json"
    meta["deviations"] = json.loads(dev.read_text()) if dev.exists() else []
    events = (
        [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()]
        if (run / "events.jsonl").exists()
        else []
    )
    meta["window_load"] = [
        {k: e.get(k) for k in ("event", "window", "load")}
        for e in events
        if e.get("event") in ("window_start", "window_stop")
    ]
    meta.update(
        image=point["row"]["image"],
        model=point["row"]["model"],
        framework=point["row"]["framework"],
        conc=point["row"]["conc"],
        exp_name=point["row"]["exp-name"],
    )
    out = run / "census.json"
    out.write_text(json.dumps(census.build(meta, windows), indent=1))
    print(f"{out}: {sum(len(r) for _, r in windows)} rank traces in {len(windows)} windows")
    return out


def _parse(a) -> int:
    parse_point(Path(a.run), a.jobs)
    return 0


def _report(a) -> int:
    from . import report

    censuses = [json.loads(Path(f).read_text()) for f in a.census]
    if a.summary:
        print(report.summary(censuses))
        return 0
    for c in censuses:
        print(report.markdown(c, top=a.top))
    return 0


def _problems(a) -> int:
    from . import problems

    census = Path(a.census) if a.census else Path(a.point) / "census.json"
    if not a.census and not census.exists():
        census = parse_point(Path(a.point), a.jobs)
    return problems.run(census, a.shape_trace, a.calls, Path(a.aklr), Path(a.out), a.cover, a.note)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="op_census", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("parse")
    q.add_argument("run")
    q.add_argument("--jobs", type=int, default=16, help="trace files analysed in parallel")
    q.set_defaults(fn=_parse)
    t = sub.add_parser("report")
    t.add_argument("census", nargs="+")
    t.add_argument("--top", type=int, default=30)
    t.add_argument("--summary", action="store_true", help="one row per point instead of each point's tables")
    t.set_defaults(fn=_report)
    pr = sub.add_parser("problems", help="candidate AKLR problems from a point's census and a shape pass")
    src = pr.add_mutually_exclusive_group(required=True)
    src.add_argument("--census", help="the timing census (parse's census.json)")
    src.add_argument(
        "--point", help="the timing point's directory, parsed first where it holds no census.json"
    )
    pr.add_argument("--jobs", type=int, default=16, help="with --point: trace files analysed in parallel")
    pr.add_argument(
        "--shape-trace",
        action="append",
        required=True,
        help="one rank's trace of a shape window (record_shapes; with_stack for call sites), repeated for each",
    )
    pr.add_argument(
        "--calls", action="append", default=[], help="a directory of fk-calls/1 documents, repeated"
    )
    pr.add_argument(
        "--aklr", required=True, help="an AKLR checkout: its aklr/plugins schemas are the coverage"
    )
    pr.add_argument("--out", required=True, help="directory for hot.json, coverage.json, problems.json/.md")
    pr.add_argument("--cover", type=float, default=0.9, help="hot kernels: down to this share of each phase")
    pr.add_argument(
        "--note", action="append", default=[], help="a line on the data's environment, for the head"
    )
    pr.set_defaults(fn=_problems)
    a = ap.parse_args(argv)
    return a.fn(a)

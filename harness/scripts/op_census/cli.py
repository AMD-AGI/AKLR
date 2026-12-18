# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""op_census: every GPU kernel a served point runs, by phase and operator class, and the AKLR problems they set.

parse     a point's profiler windows (point.json, traces/w*/ with one trace a rank) -> census.json: its phases,
          operator classes and every kernel with its calls a step and share of its phase, and the capture's checks.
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

    return trace.analyse(trace.load_events(path))


def parse_point(point_dir: Path, jobs: int) -> Path:
    """A point's windows -> its census.json (written in the point's directory)."""
    from concurrent.futures import ProcessPoolExecutor

    from . import census

    point = json.loads((point_dir / "point.json").read_text())
    layout = []
    for wdir in sorted((point_dir / "traces").glob("w*")):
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
    out = point_dir / "census.json"
    out.write_text(json.dumps(census.build(point, windows), indent=1))
    print(f"{out}: {sum(len(r) for _, r in windows)} rank traces in {len(windows)} windows")
    return out


def _parse(a) -> int:
    parse_point(Path(a.point), a.jobs)
    return 0


def _report(a) -> int:
    from . import report

    for f in a.census:
        print(report.markdown(json.loads(Path(f).read_text()), top=a.top))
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
    q.add_argument("point", help="the point's directory: point.json and traces/w*/")
    q.add_argument("--jobs", type=int, default=16, help="trace files analysed in parallel")
    q.set_defaults(fn=_parse)
    t = sub.add_parser("report")
    t.add_argument("census", nargs="+")
    t.add_argument("--top", type=int, default=30)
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
    pr.add_argument("--out", required=True, help="directory for hot.json, problems.json/.md")
    pr.add_argument("--cover", type=float, default=0.9, help="hot kernels: down to this share of each phase")
    pr.add_argument(
        "--note", action="append", default=[], help="a line on the data's environment, for the head"
    )
    pr.set_defaults(fn=_problems)
    a = ap.parse_args(argv)
    return a.fn(a)

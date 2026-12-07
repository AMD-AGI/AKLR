"""python3 -m fuse_kernel chains TRACE...: the chains of a phase's steps and the merges that save the most launches.
python3 -m fuse_kernel diff --before TRACE... --after TRACE...: the kernel families a change added to and took out
of a step, and the step's time on both sides (the check that a fused kernel is what serving now launches).
python3 -m fuse_kernel served LOG: which routes and which points of which ops AKLR served in that run, and why not.
python3 -m fuse_kernel census --under DIR --out FILE: the kernels one call launches, for every AKLR kernel and baseline.
python3 -m fuse_kernel opcheck --schema JSON --kernel DIR --rows ...: a candidate kernel against its op, on two clocks.
python3 -m fuse_kernel sweep --schema JSON --set NAME=V1|V2 --out DIR: variants of a kernel's constants for opcheck.
python3 -m fuse_kernel scaffold SPEC --source DIR: the package of a new op that replaces one framework function.
census and opcheck run on a GPU, from the checkout's root, in the framework's image.

TRACE is one rank's torch-profiler trace of a serving window (op_census captures them; .json or .json.gz). Give
several windows of the same rank and point to pool their steps.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from op_census import trace

from . import chains, served


def _steps(paths, phase, stage, bs, drafts: list | None = None):
    """The traces' steps of `phase` (and `stage`) with `bs` in range; `drafts`, if given, gets the DRAFT steps the
    same filter leaves out when no stage is asked for."""
    lo, hi = (int(x) for x in bs.split("-")) if bs else (0, 1 << 30)
    steps = []
    for path in paths:
        for step in trace.analyse(trace.load_events(path), path).steps:
            if not (step.phase == phase and lo <= step.bs <= hi and step.activities):
                continue
            # a draft model's steps are another model's layers: only on request
            if stage:
                if step.stage == stage:
                    steps.append(step)
            elif step.stage != "DRAFT":
                steps.append(step)
            elif drafts is not None:
                drafts.append(step)
    return steps


def _kernel_us(step) -> float:
    return sum(a[3] for a in step.activities if a[0] == "kernel")


def _row(merge: chains.Merge) -> str:
    c = merge.chain
    kernels = " + ".join(
        f"{chains.label(c.names[i])} {c.traced_us[i]:.1f}" for i in range(merge.start, merge.stop)
    )
    return (
        f"{100 * merge.share:5.2f}%  {merge.saved_us_per_step:7.1f}  {c.per_step:6.1f}  "
        f"{merge.launches_saved:2d}  {merge.kind:14s}  {kernels}"
    )


def _diff(args) -> int:
    sides = []
    for name, paths in (("before", args.before), ("after", args.after)):
        steps = _steps(paths, args.phase, args.stage, args.bs)
        if not steps:
            print(f"no {args.phase} step with GPU kernels in the {name} traces", file=sys.stderr)
            return 1
        survey = chains.survey(steps, launch_us=args.launch_us)
        sides.append((survey, chains.families(steps)))
        print(
            f"{name:6s} {survey.steps} {args.phase} steps: {survey.kernels_per_step:.0f} kernels, "
            f"{survey.traced_us_per_step / 1e3:.2f} ms traced, {survey.step_us / 1e3:.2f} ms without the tracer, per step"
        )
    (b, before), (a, after) = sides
    print(
        f"change {a.kernels_per_step - b.kernels_per_step:+.0f} kernels and {(a.step_us - b.step_us) / 1e3:+.3f} ms "
        f"per step ({100 * (a.step_us / b.step_us - 1):+.1f}%; everything the two runs differ by is in it: the "
        "rows below are the change's own part)"
    )
    print("\nlaunches/step: before  after  change   traced us/step change   kernel family")
    for c in chains.changes(before, after)[: args.top]:
        print(f"{c.before[0]:21.1f}{c.after[0]:7.1f}{c.launches:+8.1f}{c.traced_us:+24.1f}   {c.family}")
    same = chains.retimed(before, after)[: args.top]
    if same:
        print(
            "\nlaunched as often, time changed: launches/step   traced us/step before  after  change   kernel family"
        )
        for c in same:
            print(f"{c.before[0]:47.1f}{c.before[1]:22.1f}{c.after[1]:7.1f}{c.traced_us:+8.1f}   {c.family}")
    return 0


def _served(args) -> int:
    with open(args.log, errors="replace") as f:
        routes, ops, unhooked = served.parse(f)
    if not routes and not ops:
        print(
            "no [aklr plugin] or [aklr op] line: was the server started with AKLR_TRACE=all?", file=sys.stderr
        )
        return 1
    print("routes (processes that logged each result):")
    for r in sorted(routes, key=lambda r: r.target):
        results = ", ".join(
            f"{k} x{n}" for k, n in sorted(r.results.items(), key=lambda kv: kv[0] != "served")
        )
        print(f"  {r.target.removeprefix('sglang.srt.').removeprefix('vllm.')}: {results}")
    for name in unhooked:
        print(f"  {name}: not hooked on this framework version")
    print("ops (points by result):")
    for op in sorted(ops, key=lambda o: o.contract):
        print(f"  {op.contract}  {op.scenario}  [{', '.join(sorted(op.kernels)) or 'no kernel'}]")
        for result, values in sorted(op.points.items(), key=lambda kv: kv[0] != "served"):
            print(f"    {result:16s} {op.axis} {served.spans(values)}")
    if args.tree:
        with open(args.log, errors="replace") as f:
            lines = served.which(f, args.tree, args.measured)
        print(f"op points against the files of {args.tree} (* = the file that served it):")
        for line in lines:
            print(f"  {line}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="fuse_kernel", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("chains", help="chains of one phase's steps and the merges that save the most")
    p.add_argument("traces", nargs="+")
    p.add_argument("--json", help="write the survey and every merge here")
    p.add_argument(
        "--catalogue",
        help='JSON with a "kernels" table {family pattern: "heavy" | "whole" | "each"}: kinds read from source',
    )
    d = sub.add_parser(
        "diff", help="what a change took out of a step: kernel launches per step, before and after"
    )
    d.add_argument("--before", nargs="+", required=True, metavar="TRACE")
    d.add_argument("--after", nargs="+", required=True, metavar="TRACE")
    for q in (p, d):
        q.add_argument("--phase", default="decode", choices=["decode", "prefill", "mixed"])
        q.add_argument("--stage", help="only steps of this stage (e.g. VERIFY, DECODE, DRAFT)")
        q.add_argument("--bs", help="only steps with a batch size in LO-HI")
        q.add_argument(
            "--launch-us", type=float, default=chains.LAUNCH_US, help="what one launch costs back to back"
        )
        q.add_argument("--top", type=int, default=15)
    v = sub.add_parser(
        "served", help="which routes and op points AKLR served in a run, from its AKLR_TRACE=all log"
    )
    v.add_argument("log", help="the server's log (or its [aklr ...] lines)")
    v.add_argument(
        "--tree",
        type=Path,
        help="the served checkout: name the file behind each point (by kernel hash) and the files listing it",
    )
    v.add_argument(
        "--measured",
        type=Path,
        help="the server's AKLR_MEASURED_DIR: its files stand in for the checkout's of the same relative path",
    )
    n = sub.add_parser(
        "census", help="kernels launched per call by every AKLR kernel under a directory (GPU)"
    )
    n.add_argument("--under", default="aklr/plugins", help="directories, comma-separated")
    n.add_argument(
        "--scenario",
        default="",
        help="a regular expression on the schema paths: the served model's scenarios only (the server log's names)",
    )
    n.add_argument("--served", type=Path, help="a server log (AKLR_TRACE=all): its op lines' scenarios only")
    n.add_argument("--out", type=Path, required=True)
    n.add_argument("--shard", default="0/1", help="I/N: every Nth schema starting at I")
    n.add_argument(
        "--points", type=int, default=3, help="workloads per schema: 3 (smallest, middle, largest) or 1"
    )
    o = sub.add_parser(
        "opcheck", help="a candidate kernel against an op's reference, baseline and incumbent (GPU)"
    )
    o.add_argument("--schema", required=True, help="a committed kernel of the scenario: the incumbent")
    o.add_argument(
        "--kernel",
        default="",
        help="the candidate: a directory with kernel.py (entry run) and siblings; several, comma-separated",
    )
    o.add_argument("--language", help="the candidate's language when it differs from the incumbent's")
    o.add_argument(
        "--also", default="", help="other committed kernels of the scenario, comma-separated, or 'all'"
    )
    o.add_argument("--json", default="", help="append one record per row and contender to this file")
    o.add_argument("--rows", default="", help="values of the var axis (default: the schema's workloads)")
    o.add_argument("--axis", default="", help="the var axis (default: the schema's only one, else n_tokens)")
    o.add_argument("--trials", type=int, default=2)
    o.add_argument(
        "--repeat", type=int, default=1, help="read both clocks this many times, contenders in turn"
    )
    o.add_argument("--no-replay", action="store_true")
    o.add_argument(
        "--inputs",
        default="",
        help="a capture directory (capture/sitecustomize.py, FK_CAPTURE): time each row on serving's own inputs",
    )
    o.add_argument(
        "--served-trace",
        default="",
        help="a trace of the served model: say when the baseline launches none of the kernels serving runs",
    )
    o.add_argument(
        "--stress",
        type=int,
        default=0,
        help="stress each right contender: this many eager calls on dirty scratch, graph replays, CU-masked "
        "streams and two streams at once, outputs bitwise against the first call",
    )
    o.add_argument(
        "--cold",
        type=int,
        default=0,
        help="also a replay over this many input sets in turn (weights included): calls that find no operand in the caches",
    )
    ct = sub.add_parser(
        "catalogue", help="a first catalogue for a model with none: kinds and floors to fill, drafted"
    )
    ct.add_argument("traces", nargs="+")
    ct.add_argument("--census", type=Path, help="a launch census: who launches each family")
    ct.add_argument("--base", type=Path, help="an existing catalogue to extend: its entries come first")
    ct.add_argument("--bs", default="")
    ct.add_argument("--out", required=True)
    rs = sub.add_parser(
        "rescenario", help="a committed kernel file re-aimed at a scenario with no file (CPU)"
    )
    rs.add_argument("--schema", required=True)
    rs.add_argument("--set", action="append", default=[], help="AXIS=VALUE of a constant axis")
    rs.add_argument("--rows", required=True, help="the varying axis's values, comma-separated")
    rs.add_argument("--axis", default="", help="the varying axis (default: the first)")
    rs.add_argument(
        "--capture", default="", help="a capture directory: its call's constant axes (derived too)"
    )
    rs.add_argument("--out", required=True)
    ht = sub.add_parser("hits", help="the experts a MoE call reads in serving, from captured calls (CPU)")
    ht.add_argument("--inputs", required=True, help="a capture directory (serve_trace.sh --capture)")
    ht.add_argument("--contract", default="", help="a regular expression on contract ids")
    ht.add_argument("--axis", default="", help="the row axis (default: the point's first)")
    ht.add_argument("--top-k", type=int, default=None, help="when the call does not carry it")
    ht.add_argument(
        "--lengths", action="store_true", help="an attention op: the keys a row reads, not experts"
    )
    ss = sub.add_parser(
        "stress", help="a kernel's calls on dirty scratch, graph replays, CU-masked and paired streams (GPU)"
    )
    ss.add_argument("--schema", required=True, help="a committed kernel of the scenario (stressed too)")
    ss.add_argument("--kernel", default="", help="candidate directories, comma-separated")
    ss.add_argument("--axis", required=True)
    ss.add_argument("--rows", required=True, help="values of the axis, comma-separated")
    ss.add_argument("--eager", type=int, default=200)
    sw = sub.add_parser(
        "sweep", help="variants of a kernel's module-level constants, as directories opcheck takes"
    )
    src = sw.add_mutually_exclusive_group(required=True)
    src.add_argument("--schema", type=Path, help="a committed schema whose kernel sources to start from")
    src.add_argument("--kernel", type=Path, help="a directory of kernel sources to start from")
    sw.add_argument(
        "--set", action="append", default=[], help="NAME=V1|V2|...: one per constant, the product"
    )
    sw.add_argument("--out", required=True)
    sg = sub.add_parser(
        "segments", help="a step's segments between collectives by share of its time, and who runs each"
    )
    sg.add_argument("traces", nargs="+")
    sg.add_argument("--phase", default="decode")
    sg.add_argument("--stage", default="")
    sg.add_argument("--bs", default="")
    sg.add_argument("--catalogue", type=Path, help="kernel kinds (its collective entries cut the step)")
    sg.add_argument(
        "--census", type=Path, required=True, help="a launch census of the checkout (census --out)"
    )
    sg.add_argument("--served", type=Path, help="the run's AKLR lines: an op owns a kernel only if it served")
    sg.add_argument("--top", type=int, default=12)
    gp = sub.add_parser(
        "gaps",
        help="each kernel family of a step against its floor: what it returns at roofline, and who can take it",
    )
    gp.add_argument("traces", nargs="+")
    gp.add_argument("--phase", default="decode")
    gp.add_argument("--stage", default="")
    gp.add_argument("--bs", default="")
    gp.add_argument(
        "--rows",
        type=int,
        required=True,
        help="the rows each call of the step sees (requests x rows a request)",
    )
    gp.add_argument(
        "--catalogue",
        type=Path,
        required=True,
        help="the model's catalogue: kinds, and floors in its `floors` table",
    )
    gp.add_argument("--census", type=Path, help="a launch census of the checkout: who owns each kernel")
    gp.add_argument("--served", type=Path, help="the run's AKLR lines: an op owns a kernel only if it served")
    gp.add_argument(
        "--step-ms", type=float, help="the served step (step 1's): shares of it, not of the trace's step"
    )
    gp.add_argument("--top", type=int, default=25)
    gp.add_argument("--json", action="store_true", help="one JSON object a site, for an automation")
    gp.add_argument(
        "--raw", action="store_true", help="under each site, one raw kernel name its family stands for"
    )
    gp.add_argument(
        "--book", type=Path, help="a checkout with the kernel optimization book: floors of served schemas"
    )
    gp.add_argument("--tree", type=Path, help="the checkout the server ran: where its schema files are")
    gp.add_argument(
        "--shepherd",
        type=float,
        metavar="PERCENT",
        help="print shepherd's manual strategy: the schemas of provider op sites with PERCENT of the step to take",
    )
    gp.add_argument(
        "--by-family",
        action="store_true",
        help="sum the sites by kernel family (eager kernels between graph launches cut one kernel into many sites)",
    )
    st = sub.add_parser(
        "stretch",
        help="price a stretch of kernels named in launch order: the candidate a route would replace",
    )
    st.add_argument("traces", nargs="+")
    st.add_argument(
        "--kernels", required=True, help="comma-separated patterns on kernel family names, in launch order"
    )
    st.add_argument(
        "--one-launch-us",
        type=float,
        help="what the fused launch would take: the floor of all its heavy kernels' work",
    )
    st.add_argument(
        "--step-ms",
        type=float,
        default=0.0,
        help="the served step without profiler windows (SKILL step 1) to take shares of, in place of the trace's",
    )
    st.add_argument("--phase", default="decode")
    st.add_argument("--stage", default="")
    st.add_argument("--bs", default="")
    st.add_argument("--catalogue", type=Path, help="its collective entries cut the step")
    sm = sub.add_parser(
        "seams",
        help="the kernels on both sides of each collective: what a kernel that folds it would replace",
    )
    sm.add_argument("traces", nargs="+")
    sm.add_argument("--before", type=int, default=2)
    sm.add_argument("--after", type=int, default=3)
    sm.add_argument("--phase", default="decode")
    sm.add_argument("--stage", default="")
    sm.add_argument("--bs", default="")
    sm.add_argument("--catalogue", type=Path, help="its collective entries count as collectives")
    sm.add_argument("--top", type=int, default=10)
    pc = sub.add_parser(
        "pace",
        help="is the GPU what limits a step: work, collectives and idle time per rank, the graph launch",
    )
    pc.add_argument("traces", nargs="+", help="one trace per rank, of the same window")
    pc.add_argument("--phase", default="decode")
    pc.add_argument("--stage", default="")
    g = sub.add_parser("listing", help="what a scenario's workload lists miss, from opcheck --json records")
    g.add_argument("records", nargs="+", type=Path)
    r = sub.add_parser(
        "relist", help="add the rows a listing audit found to the kernel files' workload lists"
    )
    r.add_argument("records", nargs="+", type=Path)
    r.add_argument("--root", default=".", help="the AKLR checkout to change")
    r.add_argument("--gap", type=float, default=1.08, help="least ratio to the baseline for an unlisted row")
    r.add_argument(
        "--better", type=float, default=0.03, help="least margin on validate's clock over the listed kernel"
    )
    r.add_argument("--apply", action="store_true", help="write the files (default: print the plan)")
    f = sub.add_parser(
        "scaffold", help="the files of a new op that replaces one framework function, from a spec"
    )
    f.add_argument("spec", type=Path, help="JSON: see fuse_kernel/scaffold.py")
    f.add_argument(
        "--source",
        type=Path,
        required=True,
        help="the framework's source root (the directory holding its top package)",
    )
    f.add_argument(
        "--aklr", type=Path, default=Path.cwd(), help="the AKLR checkout (default: the current directory)"
    )
    f.add_argument("--force", action="store_true", help="overwrite files that exist")
    args = parser.parse_args(argv)
    if args.command == "scaffold":
        from . import scaffold

        try:
            paths = scaffold.write(args.spec, args.source, args.aklr, args.force)
        except scaffold.SpecError as error:
            print(error, file=sys.stderr)
            return 1
        print("\n".join(str(p) for p in paths))
        print(scaffold.checklist(json.loads(args.spec.read_text())))
        return 0
    if args.command == "diff":
        return _diff(args)
    if args.command == "census":
        from . import census

        return census.run(args)
    if args.command == "stretch":
        from . import segments

        steps = _steps(args.traces, args.phase, args.stage, args.bs)
        if not steps:
            print(f"no {args.phase} step with GPU kernels in these traces", file=sys.stderr)
            return 1
        known = chains.catalogue(json.loads(args.catalogue.read_text())["kernels"]) if args.catalogue else ()
        survey = chains.survey(steps, collective=chains.collectives(known))
        patterns = [k for k in args.kernels.split(",") if k]
        print(
            segments.render_stretch(
                patterns,
                segments.stretch(survey, patterns, known),
                survey,
                args.one_launch_us,
                args.step_ms * 1e3 if args.step_ms else None,
            )
        )
        return 0
    if args.command == "seams":
        from . import segments

        steps = _steps(args.traces, args.phase, args.stage, args.bs)
        if not steps:
            print(f"no {args.phase} step with GPU kernels in these traces", file=sys.stderr)
            return 1
        known = chains.catalogue(json.loads(args.catalogue.read_text())["kernels"]) if args.catalogue else ()
        cut = chains.collectives(known)
        survey = chains.survey(steps, collective=cut)
        found = segments.seams(steps, survey, cut, args.before, args.after)
        print(segments.render_seams(found, survey, args.top))
        return 0
    if args.command == "pace":
        from . import pace

        names, occupancies, calls, per_rank = [], [], [], []
        for path in args.traces:
            events = trace.load_events(path)
            steps = [
                s
                for s in trace.analyse(events, path).steps
                if s.phase == args.phase
                and s.stage == (args.stage or s.stage)
                and (args.stage or s.stage != "DRAFT")
                and len(s.activities) > 1
            ]
            names.append(Path(path).name)
            occupancies.append(pace.occupancy([s.activities for s in steps]))
            calls.append(
                pace.host_calls(events, [(s.cpu_start, s.cpu_end) for s in steps], trace.RUNTIME_CATS)
            )
            per_rank.append([s.activities for s in steps])
        synced = pace.sync(per_rank) if len(per_rank) > 1 else None
        print(pace.render(names, occupancies, calls, synced))
        return 0
    if args.command == "segments":
        from . import segments

        steps = _steps(args.traces, args.phase, args.stage, args.bs)
        if not steps:
            print(f"no {args.phase} step with GPU kernels in these traces", file=sys.stderr)
            return 1
        book = json.loads(args.catalogue.read_text()) if args.catalogue else {}
        known = chains.catalogue(book["kernels"]) if book else ()
        survey = chains.survey(steps, collective=chains.collectives(known))
        serving = segments.served_contracts(args.served.read_text().splitlines()) if args.served else None
        log = args.served.read_text(errors="replace").splitlines() if args.served else []
        census_lines = args.census.read_text().splitlines()
        for cut in segments.census_cut(census_lines):
            print(
                f"(!) the census of {cut} did not finish: its kernels may read as nobody's or as a baseline",
                file=sys.stderr,
            )
        owners = segments.owners(census_lines, segments.framework_of(log))
        print(
            segments.render(survey, owners, args.top, serving, known, segments.labels(book.get("segments")))
        )
        return 0
    if args.command == "gaps":
        from . import gaps, segments

        drafts: list = []
        steps = _steps(args.traces, args.phase, args.stage, args.bs, drafts)
        if drafts and steps:
            per = sum(_kernel_us(d) for d in drafts) / len(steps)
            served = args.step_ms * 1e3 if args.step_ms else None
            share = f", {100 * per / served:.1f}% of the served step" if served else ""
            print(
                f"the draft model's steps are left out: {len(drafts)} of them, {per / 1e3:.2f} ms of kernels a "
                f"ranked step{share}; --stage DRAFT ranks them",
                file=sys.stderr,
            )
        if not steps:
            print(f"no {args.phase} step with GPU kernels in these traces", file=sys.stderr)
            return 1
        book = json.loads(args.catalogue.read_text())
        known = chains.catalogue(book["kernels"])
        survey = chains.survey(steps, collective=chains.collectives(known))
        serving = segments.served_contracts(args.served.read_text().splitlines()) if args.served else None
        census = args.census.read_text().splitlines() if args.census else []
        for cut in segments.census_cut(census):
            print(
                f"(!) the census of {cut} did not finish: its kernels may read as nobody's or as a baseline",
                file=sys.stderr,
            )
        step_us = args.step_ms * 1e3 if args.step_ms else None
        log = args.served.read_text(errors="replace").splitlines() if args.served else []
        owners = segments.owners(census, segments.framework_of(log))
        served = gaps.served_files(log)
        found = gaps.gaps(
            survey,
            owners,
            args.rows,
            book.get("floors", {}),
            step_us,
            serving,
            gaps.schema_files(census, segments.framework_of(log)),
            served,
            args.book,
            args.tree,
            gaps.served_points(log),
            int(args.bs.split("-")[1])
            if args.bs and args.bs.split("-")[0] == args.bs.split("-")[1]
            else None,
        )
        mix = gaps.served_requests(log)
        if mix:
            traced: dict[int, int] = {}
            for step in steps:
                traced[step.bs] = traced.get(step.bs, 0) + 1
            top = sorted(mix.items(), key=lambda x: -x[1])[:8]
            print(
                "the log's decode steps by requests (every level it covers): "
                + ", ".join(f"{n}: {100 * f:.0f}%" for n, f in top)
                + "; this trace's: "
                + ", ".join(
                    f"{n}: {100 * c / len(steps):.0f}%"
                    for n, c in sorted(traced.items(), key=lambda x: -x[1])[:5]
                )
                + " (run once a served level with --bs, --rows its rows)",
                file=sys.stderr,
            )
        known_contracts = {c for entry in owners.values() for _, c in entry["op"]}
        missing = sorted(set(served.values()) - known_contracts)
        if missing:
            print(
                f"the census covers no schema of {len(missing)} contracts the run served ({', '.join(missing[:6])}"
                f"{', ...' if len(missing) > 6 else ''}): their kernels read as nobody's; census their directories",
                file=sys.stderr,
            )
        idle = gaps.unmatched_floors(
            {g.site for g in found}, book.get("floors", {}), {g.site: g.raw for g in found}
        )
        if idle:
            print(
                f"{len(idle)} floors match no site of these steps (written for another build's neighbours?): "
                + "; ".join(idle[:6]),
                file=sys.stderr,
            )
        if args.by_family:
            print("family | calls/step | share | gap (floored sites) | share with a floor | who | ops")
            for f in gaps.by_family(found)[: args.top]:
                print(
                    f"{f['family'][:48]} | {f['calls']:.1f} | {100 * f['share']:.2f}% | {100 * f['gap']:.2f}% | "
                    f"{100 * f['floored']:.2f}% | {'/'.join(sorted(f['who']))} | {', '.join(sorted(f['ops']))[:60]}"
                )
            return 0
        if args.shepherd is not None:  # the table first: the shepherd lines name only provider sites
            print(gaps.render(found, step_us or survey.step_us, args.rows, args.top))
            print(gaps.shepherd(found, args.rows, args.shepherd / 100))
        elif args.json:
            for g in found:
                print(
                    json.dumps(
                        {**asdict(g), "family": g.family, "attainment": g.attainment, "adjusted": g.adjusted}
                    )
                )
        else:
            raw = gaps.raw_names(steps) if args.raw else None
            print(gaps.render(found, step_us or survey.step_us, args.rows, args.top, raw))
        return 0
    if args.command == "relist":
        from . import relist

        return relist.run(args)
    if args.command == "listing":
        from . import opcheck

        records = [
            json.loads(line) for path in args.records for line in path.read_text().splitlines() if line
        ]
        for scenario in sorted({r["scenario"] for r in records}):
            print(scenario)
            opcheck.print_listing([r for r in records if r["scenario"] == scenario])
        return 0
    if args.command == "rescenario":
        from . import rescenario

        return rescenario.run(args)
    if args.command == "hits":
        from . import hits

        return hits.run(args)
    if args.command == "catalogue":
        from . import draft_catalogue, segments

        census = args.census.read_text().splitlines() if args.census else ()
        for cut in segments.census_cut(census):
            print(
                f"(!) the census of {cut} did not finish: its kernels may read as nobody's or as a baseline",
                file=sys.stderr,
            )
        base = json.loads(args.base.read_text()) if args.base else None
        steps = _steps(args.traces, "decode", "", args.bs)
        if not steps:
            print(
                "no decode step with GPU kernels in these traces (an empty profiler window?)", file=sys.stderr
            )
            return 1
        found = draft_catalogue.draft(steps, census, base=base)
        Path(args.out).write_text(json.dumps(found, indent=1) + "\n")
        print(f"{len(found['kernels'])} kernel kinds, {len(found['floors_todo'])} floors to fill: {args.out}")
        return 0
    if args.command == "stress":
        from . import opcheck

        return opcheck.stress_run(args)
    if args.command == "sweep":
        from . import sweep

        return sweep.run(args)
    if args.command == "opcheck":
        from . import opcheck

        return opcheck.run(args)
    if args.command == "served":
        return _served(args)

    steps = _steps(args.traces, args.phase, args.stage, args.bs)
    if not steps:
        print(f"no {args.phase} step with GPU kernels in these traces", file=sys.stderr)
        return 1
    known = chains.catalogue(json.loads(open(args.catalogue).read())["kernels"]) if args.catalogue else ()
    survey = chains.survey(steps, launch_us=args.launch_us, collective=chains.collectives(known))
    merges = chains.merges(survey)
    best = chains.best(merges)
    runs_only = sum(m.saved_us_per_step for m in merges if m.kind == "light run")

    def saved(launches) -> float:
        return sum((len(c.names) - launches(c)) * c.per_step * survey.launch_us for c in survey.chains)

    shared_nothing = saved(lambda c: chains.launches_without_waits(c, known))
    last_finisher = saved(lambda c: chains.launches_last_finisher(c, known))
    one_each = saved(lambda c: 1)
    light = sum(c.per_step * sum(c.light) for c in survey.chains)
    print(
        f"{survey.steps} {args.phase} steps: {survey.kernels_per_step:.0f} kernels and {survey.traced_us_per_step / 1e3:.2f} ms "
        f"traced per step; tracer floor {survey.floor_us:.1f} us, launch {survey.launch_us:.1f} us "
        f"-> {survey.step_us / 1e3:.2f} ms per step without the tracer"
    )
    print(
        f"{len(survey.chains)} distinct chains; {light:.0f} light kernels per step ({100 * light / survey.kernels_per_step:.0f}%)"
    )
    print("  launches saved, as a share of the step, by how far the kernels of a chain are fused:")
    print(
        f"    {100 * runs_only / survey.step_us:5.1f}%  every run of two or more light kernels as one launch"
    )
    print(
        f"    {100 * shared_nothing / survey.step_us:5.1f}%  tier A: prologue + one heavy kernel + element-wise epilogue; workgroups share nothing"
    )
    print(
        f"    {100 * last_finisher / survey.step_us:5.1f}%  tier A+: the last workgroup to finish a heavy kernel does the light work that follows; one launch per heavy kernel"
    )
    print(
        f"    {100 * one_each / survey.step_us:5.1f}%  tier B: one launch per chain; workgroups wait for each other (tagged mailbox)"
    )
    count, net, floor = chains.movers(steps, survey.floor_us, survey.launch_us)
    print(
        f"  kernels that only move, cast or fill data: {count:.0f} a step, {100 * net / survey.step_us:.1f}% of the "
        f"step by their time ({100 * floor / survey.step_us:.1f}% by the launch floor)"
    )
    cut = chains.collective_counts(steps, chains.collectives(known))
    print(
        "  chains are cut at: "
        + (
            ", ".join(f"{name} x{n:.0f}" for name, n in cut.items())
            or "no collective: at the kernel each layer launches once"
        )
    )
    print("\nshare   us/step  /step   -n  kind            kernels (traced us)")
    for merge in best[: args.top]:
        print(_row(merge))
    print(
        "\nthe chains with most launches, as tier A would launch them (| starts a launch; h heavy, w whole, e each, o once):"
    )
    for chain in sorted(survey.chains, key=lambda c: -c.per_step * len(c.names))[: min(args.top, 6)]:
        starts = set(chains.partition(chain, known))
        words = []
        for i, (name, light) in enumerate(zip(chain.names, chain.light)):
            mark = chains.kind(name, light, known)[0]
            words.append(("| " if i in starts and i else "") + f"{chains.label(name)}:{mark}")
        print(f"  x{chain.per_step:.0f}  {len(chain.names)} -> {len(starts)}:  " + " ".join(words))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(
                {"survey": asdict(survey), "step_us": survey.step_us, "merges": [asdict(m) for m in merges]},
                f,
            )
    return 0

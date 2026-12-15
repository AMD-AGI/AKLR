"""python3 -m fuse_kernel chains TRACE...: the chains of a phase's steps and the merges that save the most launches.
python3 -m fuse_kernel diff --before TRACE... --after TRACE...: the kernel families a change added to and took out
of a step, and the step's time on both sides (the check that a fused kernel is what serving now launches).
python3 -m fuse_kernel served LOG: which routes and which points of which ops AKLR served in that run, and why not.
python3 -m fuse_kernel census --under DIR --out FILE: the kernels one call launches, for every AKLR kernel and baseline.
python3 -m fuse_kernel opcheck --schema JSON --kernel DIR --rows ...: a candidate kernel against its op, on two clocks.
python3 -m fuse_kernel sweep --schema JSON --set NAME=V1|V2 --out DIR: variants of a kernel's constants for opcheck.
python3 -m fuse_kernel scaffold SPEC --source DIR: the package of a new op that replaces one framework function.
python3 -m fuse_kernel scaffold --whole-layer SPEC --aklr DIR --kernel-dir DIR: a whole-layer launch's op package
and its kernel.py and runtime.py templates (contract with attrs and ranks, DistOp stubs, the api, no route yet).
python3 -m fuse_kernel carry --package DIR --entry M --replacements FILE --out DIR [--audit]: a framework's
multi-file kernel package flattened into a schema's one directory, by an exact replacement list; --audit DIR
checks a directory of sources against AKLR's kernel rules, file and line.
torchrun ... -m fuse_kernel stages --model KEY --out DIR: a whole-layer kernel's time by stage from its own stamps;
stages --report DIR reads the run again on the CPU.
python3 -m fuse_kernel triage --report R [--forge-run F] --out DIR: the stages' losses (and a forge run's rounds)
told structure, tune or side branch, and whether a hand-written skeleton should come first (--survey S [--census C]
[--hits H] [--server-log L]: a single op's sites, floor, structure, tune or not on path); skeleton new | check |
handoff: that skeleton started from a triage item, checked ready, and handed to forge as its before_loop.sh.
python3 -m fuse_kernel scaffold --from-trace TRACE... --kernel FAMILY --source DIR --contract NAME (--model KEY
--config JSON --tp N | --calls JSON): the spec, starting kernel, package and schemas of a new op, from a served trace;
where a route there breaks the framework's hook rule (a library's function, aiter's), none, and with --provider the
function as an op of AKLR's provider for the library.
python3 -m fuse_kernel pr-lint --repo DIR --branch REF [--main REF]: before a PR is pushed, main's CI lint and the
changed tests' pytest on the branch and on main, every error told the branch's own or main's.
python3 -m fuse_kernel milestone --pair DIR [--measured DIR] [--expect C=LO:HI,...]: a milestone's pair in one table, the
levels, each arm's decode share, the ops served by level against those registered, the estimate against the gain.
python3 -m fuse_kernel compile-check --entry FILE.py:FUNCTION [--arch gfx950]: a FlyDSL kernel compiled with no GPU,
its ISA's registers, LDS, spills and a CU's workgroups (in the framework's image, no card).
python3 -m fuse_kernel mfma-hazard --schema FILE|DIR | --isa FILE|DIR: each scaled MFMA of a kernel's ISA whose result
sits on its own source or whose source an instruction overwrites inside its read window (no card).
python3 -m fuse_kernel key-check --schema FILE|DIR --calls FILE|DIR: the calls serving makes (a capture's, or
written by hand) against the op's dispatch key, each group served or why not, the argument the key turns away
named (CPU, before a card).
python3 -m fuse_kernel mixed TRACE --concurrency C --model M --tp N: a window's steps that carry a prefill told from its
decode steps, their share, and those steps priced line by line (a window taken under load).
python3 -m fuse_kernel pack-tree --repo DIR --ref REF [--harness-ref REF] --out FILE: a milestone's tree as one
tarball, the skill's tools in it, checked before it goes to a node.
python3 -m fuse_kernel post-forge schemas|tree|validate ...: the step after a forge: a branch's own schemas over the tree it
is merged into (three dots), the branches merged and packed as one tree, its validate on a card beside the served impl
and the forge's start, the compiled AITER modules seeded into the box.
python3 -m fuse_kernel reprice --price LEVEL.json... --families NAMES --measured FILE.json [--old C=POINTS,...]: an op's
points read again on its measured ratio and every kernel it replaces, against the points priced before.
python3 -m fuse_kernel stage-pod --name NAME --tree TGZ ... (--pair | --check) --write FILE: a milestone's script for
a SaFE pod's runner, the checks MiniMax-M3.1's milestone 2 learned by hand built in.
census and opcheck run on a GPU, from the checkout's root, in the framework's image.

TRACE is one rank's torch-profiler trace of a serving window (op_census captures them; .json or .json.gz). Give
several windows of the same rank and point to pool their steps.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import asdict
from dataclasses import replace as dc_replace
from pathlib import Path

from op_census import trace

from . import chains, served


def _bs_range(bs: str) -> tuple[int, int]:
    """--bs as (lo, hi): "LO-HI", or one count alone; empty takes every step."""
    if not bs:
        return 0, 1 << 30
    lo, _, hi = bs.partition("-")
    return int(lo), int(hi or lo)


def _steps(paths, phase, stage, bs, drafts: list | None = None):
    """The traces' steps of `phase` (and `stage`) with `bs` in range; `drafts`, if given, gets the DRAFT steps the
    same filter leaves out when no stage is asked for."""
    lo, hi = _bs_range(bs)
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


def _no_steps(paths, phase: str, bs: str = "", name: str = "these") -> None:
    """Say no `phase` step was kept, and what the traces hold instead: a window that caught another phase (Kimi-K3
    SGLang at 48 requests: 11 prefill steps of 2 requests and no decode step), or `--bs` leaving the steps out."""
    held: dict[tuple, int] = {}
    for path in paths:
        for step in trace.analyse(trace.load_events(path), path).steps:
            if step.activities:
                key = (step.phase, step.stage, step.bs)
                held[key] = held.get(key, 0) + 1
    if not held:
        why = "no step with GPU kernels at all (an empty profiler window?)"
    else:
        top = sorted(held.items(), key=lambda kv: -kv[1])[:4]
        why = "they hold " + ", ".join(f"{n} {p} steps ({s}, {b} requests)" for (p, s, b), n in top)
        if not any(p == phase for p, _, _ in held):
            why += f": the window caught no {phase} step; capture again once the requests {phase} together"
        elif bs:
            why += f": --bs {bs} leaves out every {phase} step of them"
    print(f"no {phase} step with GPU kernels in {name} traces: {why}", file=sys.stderr)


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


def _wall(steps) -> tuple[float, float]:
    """(span, busy) us a step, medians: the first kernel's start to the last one's end, and the time some kernel
    runs (kernels on two streams at once counted once)."""
    from .pace import _union

    spans, busy = [], []
    for step in steps:
        kernels = [(a[2], a[2] + a[3]) for a in step.activities if a[0] == "kernel"]
        if kernels:
            spans.append(max(e for _, e in kernels) - min(s for s, _ in kernels))
            busy.append(_union(kernels))
    return (statistics.median(spans), statistics.median(busy)) if spans else (0.0, 0.0)


def _diff(args) -> int:
    sides = []
    for name, paths in (("before", args.before), ("after", args.after)):
        steps = _steps(paths, args.phase, args.stage, args.bs)
        if not steps:
            _no_steps(paths, args.phase, args.bs, f"the {name}")
            return 1
        survey = chains.survey(steps, launch_us=args.launch_us)
        span, busy = _wall(steps)
        sides.append((survey, chains.families(steps), span))
        print(
            f"{name:6s} {survey.steps} {args.phase} steps: {survey.kernels_per_step:.0f} kernels, "
            f"{survey.traced_us_per_step / 1e3:.2f} ms of kernels ({survey.step_us / 1e3:.2f} without the tracer), "
            f"{span / 1e3:.2f} ms from the first kernel's start to the last one's end, the GPU busy "
            f"{busy / 1e3:.2f} ms of it, per step"
            + (
                f"; {(survey.traced_us_per_step - busy) / 1e3:.2f} ms of kernels ran beside another stream's"
                if survey.traced_us_per_step - busy > 0.05 * busy
                else ""
            )
        )
    (b, before, b_span), (a, after, a_span) = sides
    # a step's own time is its span: kernels on two streams at once add up past it (a shared expert beside the
    # routed GEMMs read -3.9 ms a step summed where the step took 0.42 ms less)
    print(
        f"change {a.kernels_per_step - b.kernels_per_step:+.0f} kernels and {(a_span - b_span) / 1e3:+.3f} ms per "
        f"step ({100 * (a_span / b_span - 1):+.1f}%, the span: everything the two runs differ by is in it); the "
        f"kernels' own time {(a.step_us - b.step_us) / 1e3:+.3f} ms. The rows below are the change's own part, "
        "each family's time summed: where kernels run beside another stream's, the rows do not add up to the step's "
        "change"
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
        lines = f.readlines()
    routes, ops, unhooked = served.parse(lines)
    if not routes and not ops:
        print(served.diagnose(lines)[0], file=sys.stderr)
        return 1
    for line in served.diagnose(
        lines
    ):  # where AITER's entry point is checked is the serving image: census does
        print(line)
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
        print(f"  {op.contract}  {op.scenario}  [{', '.join(sorted(op.kernels)) or 'nothing served'}]")
        for result, values in sorted(op.points.items(), key=lambda kv: kv[0] != "served"):
            print(f"    {result:16s} {op.axis} {served.spans(values)}")
        for result, n in sorted(op.unpointed.items()):
            why = (
                ": its committed files carry no measurement (CI's bot writes them); it serves nothing until then"
                if result == "not_measured"
                else ""
            )
            print(f"    {result:16s} no point, {n} processes{why}")
    if args.tree:
        with open(args.log, errors="replace") as f:
            lines = served.which(f, args.tree, args.measured)
        print(f"op points against the files of {args.tree} (* = the file that served it):")
        for line in lines:
            print(f"  {line}")
    return 0


def _price(args) -> int:
    from . import pace, price

    book = json.loads(args.catalogue.read_text()) if args.catalogue else {}
    known = chains.catalogue(book.get("kernels", {}))
    w = price.weights(args.model)
    counts = (w.experts.count, w.draft_experts.count)
    hit = price.hits_of(args.hits.read_text(), counts) if args.hits else {}
    taken = []
    for spec in args.level:
        c, rows, step_ms, path = spec.split(":", 3)
        c, rows = int(c), int(rows)
        events = trace.load_events(path)
        lo = (c * 9 + 9) // 10  # serve_trace's window: decode steps of at least 90% of the wave's requests
        steps = [
            s
            for s in trace.analyse(events, path).steps
            if s.phase == args.phase and s.stage != "DRAFT" and s.activities and lo <= s.bs <= c
        ]
        if not steps:
            _no_steps([path], args.phase, f"{lo}-{c}")
            continue
        survey = chains.survey(steps, collective=chains.collectives(known))
        spans = [(s.cpu_end - s.cpu_start) / 1e3 for s in steps if s.cpu_end > s.cpu_start]
        host = statistics.median(spans) if spans else None
        calls = pace.host_calls(events, [(s.cpu_start, s.cpu_end) for s in steps], trace.RUNTIME_CATS)
        work = price.host_work(calls, survey)
        occupied = pace.occupancy([s.activities for s in steps], chains.collectives(known))
        work["idle"] = (
            occupied.idle if occupied else 0.0
        )  # the GPU's share of the step with no kernel running
        taken.append((c, rows, float(step_ms) if step_ms else None, host, survey, work))
    if not taken:
        return 1
    points = [
        (2 * (args.tp - 1) / args.tp * rows * w.hidden * 2, us - survey.tracer_us)
        for _, rows, _, _, survey, _ in taken
        for _, _, us in price.all_reduces(survey)
    ]
    fit = price.fit_collectives(points) if args.tp > 1 else None
    served = {}
    for spec in args.served or []:
        c, result, *log = spec.split(":", 2)
        served[int(c)] = (Path(result), Path(log[0]) if log and log[0] else None)
    levels = []
    for c, rows, step_ms, host, survey, work in taken:
        levels.append(
            price.price(
                survey,
                book,
                w,
                args.tp,
                c,
                rows,
                step_ms,
                host,
                hit,
                args.attention_mb,
                args.context or price.CONTEXT,
                fit[0] if fit else None,
                args.ceiling * 1e12 if args.ceiling else price.CEILING,
                args.efficiency or price.EFFICIENCY,
                args.gather_efficiency or price.GATHER_EFFICIENCY,
                work,
            )
        )
        if c in served and step_ms:
            result, log = served[c]
            levels[-1].decode_share, levels[-1].decode_why = price.served_share(result, c, step_ms, log)
    head = [
        f"weights a step reads, before the split over {args.tp} ranks: experts {w.experts.count} x "
        f"{w.experts.mb:.1f} MB x {w.experts.layers} layers (top {w.experts.top_k})"
        + (
            f", draft experts {w.draft_experts.count} x {w.draft_experts.mb:.1f} MB x {w.draft_experts.layers} "
            f"(top {w.draft_experts.top_k})"
            if w.draft_experts.count
            else ""
        )
        + f"; dense {w.dense_mb / 1e3:.2f} GB, the draft's {w.draft_dense_mb / 1e3:.2f}, the head {w.head_mb / 1e3:.2f}; "
        f"not read whole: {w.skipped_mb / 1e3:.1f} GB (embeddings, encoders)",
        (
            f"all-reduces on these traces: {fit[0]:.1f} us + the payload at {fit[1]:.0f} GB/s (a line through "
            f"{len(points)} sites); the floor takes the hand-off and the links' {price.LINK / 1e9:.0f} GB/s a peer"
            if fit
            else "all-reduces: fewer than two payloads on these traces, the hand-off is gaps' "
            f"{gaps_sync()} us"
        ),
    ]
    text = "\n\n".join(
        ["\n".join(head), *(price.render(l, args.efficiency or price.EFFICIENCY) for l in levels)]
    )
    if len(levels) > 1:
        text += "\n\n" + price.across(
            levels, claims=json.loads(args.claimed.read_text()) if args.claimed else None
        )
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "price.txt").write_text(text + "\n")
        for level in levels:
            d = args.out / f"c{level.concurrency}"
            d.mkdir(exist_ok=True)
            (d / "price.json").write_text(json.dumps(price.as_json(level), indent=1) + "\n")
        drafted = {}
        for _, _, _, _, survey, _ in taken:
            for key, spec in price.floors(w, survey, book, args.tp, hit).items():
                drafted.setdefault(key, spec)
        (args.out / "floors.json").write_text(json.dumps({"floors": drafted}, indent=1) + "\n")
    return 0


def gaps_sync() -> float:
    from . import gaps

    return gaps.SYNC_US


def _scaffold_layer(args) -> int:
    from . import scaffold, scaffold_layer

    if args.spec or args.from_trace:
        print("--whole-layer takes its SPEC itself, and no --from-trace", file=sys.stderr)
        return 2
    spec = json.loads(args.whole_layer.read_text())
    if args.schemas_only:
        # the package written and filled in already: the schemas of the spec's points from the kernel directory
        if not (spec.get("points") and spec.get("rows") and args.kernel_dir):
            print("--schemas-only takes the spec's points and rows, and --kernel-dir", file=sys.stderr)
            return 2
    else:
        try:
            paths = scaffold_layer.write(args.whole_layer, args.aklr, args.kernel_dir, args.force)
        except scaffold.SpecError as error:
            print(error, file=sys.stderr)
            return 1
        print("\n".join(str(p) for p in paths))
    schemas = []
    if spec.get("points") and spec.get("rows") and args.kernel_dir:
        job = {
            **spec,
            "points": scaffold_layer.points(spec),
            "kernel_dir": str(args.kernel_dir.resolve()),
            "language": spec.get("language", "flydsl"),
        }
        try:
            schemas = scaffold.write_schemas(job, args.aklr, getattr(args, "author", ""))
            print("\n".join(str(p) for p in schemas))
        except scaffold.SpecError as error:
            print(f"(!) no schemas: {error}", file=sys.stderr)
            if args.schemas_only:
                return 1
    if not args.schemas_only:
        print(scaffold_layer.checklist(spec, args.kernel_dir, schemas))
    return 0


def _extra_sources(items: list[str]) -> dict[str, Path]:
    """--source-extra PKG=DIR, each."""
    found = {}
    for item in items:
        package, sep, directory = item.partition("=")
        if not (sep and package and directory):
            raise SystemExit(f"--source-extra {item!r}: PKG=DIR")
        found[package] = Path(directory)
    return found


def _scaffold_provider(args, spec_path: Path) -> int:
    """The library's function as an op of AKLR's provider for it (provider_op.py): its package, or its schemas alone."""
    from . import provider_op, scaffold

    try:
        paths, schemas, notes = provider_op.write(
            spec_path,
            args.source,
            args.aklr,
            package=args.package,
            force=args.force,
            schemas_only=args.schemas_only,
            author=args.author,
        )
    except scaffold.SpecError as error:
        print(error, file=sys.stderr)
        return 1
    print("\n".join(str(p) for p in [*paths, *schemas]))
    for note in notes:
        print(f"(!) {note}", file=sys.stderr)
    return 0


def _scaffold(args) -> int:
    from . import scaffold

    if args.whole_layer:
        return _scaffold_layer(args)
    if args.source is None:
        print("scaffold takes --source (the framework's source root)", file=sys.stderr)
        return 2
    spec_path = args.spec
    if args.from_trace:
        from . import adapters, entry, from_trace, shapes, trace_site

        if spec_path or not (args.kernel and args.contract):
            print("--from-trace takes --kernel and --contract, and no SPEC", file=sys.stderr)
            return 2
        if (
            args.schemas_only
        ):  # the spec and the package an earlier run wrote, filled in by hand: kept as they are
            spec_path = (args.out or Path(f"scaffold-{args.contract}")) / "spec.json"
            if not spec_path.is_file():
                print(f"--schemas-only reads the spec an earlier run wrote: no {spec_path}", file=sys.stderr)
                return 2
            return _scaffold_provider(args, spec_path) if args.provider else _schemas_only(args, spec_path)
        try:
            built = from_trace.build(
                args.from_trace,
                args.kernel,
                args.source,
                framework=args.framework,
                contract=args.contract,
                package=args.package,
                description=args.description,
                versions=[v for v in args.versions.split(",") if v] or None,
                rows=[int(r) for r in args.rows.split(",") if r] or None,
                caller=args.caller or None,
                calls=args.calls,
                model=args.model,
                config=args.config,
                tp=args.tp,
                phase=args.phase,
                extra=_extra_sources(args.source_extra),
                aklr=args.aklr,
                provider=args.provider,
                hook_only=args.hook_only,
            )
        except (
            from_trace.FromTraceError,
            trace_site.SiteError,
            entry.EntryError,
            shapes.ShapeError,
            adapters.AdapterError,
        ) as error:
            print(error, file=sys.stderr)
            return 1
        if args.hook_only:  # the route chosen and its verdict, nothing written
            print("\n".join(built.report))
            for warning in built.warnings:
                print(f"(!) {warning}", file=sys.stderr)
            return 0 if built.spec["hook"]["ok"] else 3
        spec_path, kernel_dir = from_trace.write(built, args.out or Path(f"scaffold-{args.contract}"))
        print("\n".join(built.report))
        for warning in built.warnings:
            print(f"(!) {warning}", file=sys.stderr)
        print(f"spec: {spec_path}\nstarting kernel: {kernel_dir / 'kernel.py'}")
        if args.dry_run:
            print(
                f"next: python3 -m fuse_kernel scaffold {spec_path} --source {args.source}"
                + (" --provider" if args.provider else "")
                + " --aklr <checkout>"
            )
            return 0
    elif spec_path is None:
        print("scaffold takes a SPEC, or --from-trace", file=sys.stderr)
        return 2
    if args.provider:
        return _scaffold_provider(args, spec_path)
    if args.schemas_only:
        return _schemas_only(args, spec_path)
    spec = json.loads(spec_path.read_text())
    hook = spec.get("hook") or {}
    if not hook.get("ok", True):  # a route there breaks the rule the framework's hook states
        where = (hook.get("rule") or {}).get("where") or "the plugin's hook"
        print(
            f"(!) no route package: {hook['verdicts'][0]['why']} ({where}); --provider writes the library's op as "
            "AKLR's provider op",
            file=sys.stderr,
        )
        return 1
    try:
        paths = scaffold.write(spec_path, args.source, args.aklr, args.force)
    except scaffold.SpecError as error:
        print(error, file=sys.stderr)
        return 1
    print("\n".join(str(p) for p in paths))
    schemas = _schemas(args, spec_path, spec)
    print(scaffold.checklist(spec, args.aklr, schemas))
    return 0


def _schemas(args, spec_path: Path, spec: dict) -> list[Path]:
    """The route package's schemas, where its points, kernel and index inputs' distributions allow."""
    from . import scaffold

    again = f"python3 -m fuse_kernel scaffold {spec_path} --source {args.source} --schemas-only --aklr {args.aklr}"
    if not (spec.get("points") and spec.get("kernel_dir")):
        return []
    waiting = scaffold.waiting(spec, scaffold.package_dir(spec, args.aklr) / "contract.py")
    if waiting:
        print(
            f"(!) no schemas yet: {', '.join(waiting)} wait for their distributions (contract.py, TODO(index)); "
            f"then {again}",
            file=sys.stderr,
        )
        return []
    try:
        schemas = scaffold.write_schemas(spec, args.aklr, getattr(args, "author", ""))
    except scaffold.SpecError as error:
        print(
            f"(!) no schemas: {error}; in the framework's image, from the checkout: {again}", file=sys.stderr
        )
        return []
    print("\n".join(str(p) for p in schemas))
    return schemas


def _schemas_only(args, spec_path: Path) -> int:
    """The schemas of a route package written and filled in already (the contract's distributions picked, an axis
    renamed): nothing else rewritten."""
    from . import scaffold

    spec = json.loads(spec_path.read_text())
    if not (scaffold.package_dir(spec, args.aklr) / "contract.py").is_file():
        print(
            f"--schemas-only: no {scaffold.package_dir(spec, args.aklr) / 'contract.py'} (scaffold the package first)",
            file=sys.stderr,
        )
        return 1
    return 0 if _schemas(args, spec_path, spec) else 1


def add_cold(parser) -> None:
    """opcheck's cold clocks (opcheck.py's --cold); sweep takes them too, for the opcheck command it prints."""
    parser.add_argument(
        "--cold",
        type=int,
        nargs="?",
        const=-1,
        default=0,
        help="both clocks on copies of the read-only inputs, each call the next copy (past the MALL, the L2s and "
        "--cold-span-gb of addresses); K copies when given, else as many as that takes",
    )
    parser.add_argument(
        "--cold-min-mb",
        type=int,
        default=16,
        help="--cold copies the read-only inputs of this many MB or more",
    )
    parser.add_argument(
        "--cold-span-gb",
        type=float,
        default=8.0,
        help="--cold: the copies together span this many GiB of addresses at least (a model's other layers' weights)",
    )


def main(argv=None) -> int:
    if (argv if argv is not None else sys.argv[1:])[:1] == ["fleet"]:  # several forge runs: its own arguments
        from . import fleet

        return fleet.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["pr-lint"]:
        from . import pr_lint

        return pr_lint.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["milestone"]:
        from . import milestone

        return milestone.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["compile-check"]:
        from . import compile_check

        return compile_check.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["mfma-hazard"]:
        from . import mfma_hazard

        return mfma_hazard.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["key-check"]:
        from . import key_check

        return key_check.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["mixed"]:
        from . import mixed

        return mixed.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["pack-tree"]:
        from . import pack_tree

        return pack_tree.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["post-forge"]:
        from . import post_forge

        return post_forge.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["reprice"]:
        from . import reprice

        return reprice.main((argv if argv is not None else sys.argv[1:])[1:])
    if (argv if argv is not None else sys.argv[1:])[:1] == ["stage-pod"]:
        from . import stage_pod

        return stage_pod.main((argv if argv is not None else sys.argv[1:])[1:])
    import warnings

    # aiter's own pandas deprecations, four lines a contender in opcheck and census: nothing of ours to act on
    warnings.filterwarnings("ignore", module=r"aiter_meta(\.|$)")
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
    ro = sub.add_parser(
        "routes", help="served routing a layer and rows: distinct experts, from serve_trace.sh --routes DIR"
    )
    ro.add_argument("dir", type=Path, help="the directory serve_trace.sh --routes wrote")
    ro.add_argument(
        "--rows", default="", help="the rows to show, comma-separated (default every one served often)"
    )
    ro.add_argument("--calls", type=int, default=20, help="a layer's fewest calls at a row count to show it")
    ro.add_argument("--per-layer", action="store_true", help="each layer's median/p90 of distinct experts")
    ro.add_argument(
        "--steady",
        action="store_true",
        help="leave out each process's first steps, before the steady state (a run's start reads fewer experts)",
    )
    ro.add_argument("--json", type=Path, help="write the summary as JSON")
    ro.add_argument(
        "--hits",
        type=Path,
        help="write {experts a layer: {rows: {experts, source, ...}}} (the layers' mean of a layer's median, measured "
        "here, or missing where a width named by --recipe/--conc, --schema or --widths was not)",
    )
    ro.add_argument(
        "--recipe",
        type=Path,
        help="the serving recipe: a request's rows a step (1 + its draft tokens) times each --conc is a width to measure",
    )
    ro.add_argument("--conc", default="", help="the daily concurrencies (e2e.yaml's), with --recipe")
    ro.add_argument(
        "--schema",
        default="",
        help="schema files, comma-separated: every row their workloads list is a width to measure (an op's widths)",
    )
    ro.add_argument("--widths", default="", help="more widths to measure, comma-separated")
    ro.add_argument(
        "--experts",
        type=int,
        help="the routed experts the widths are for (default the schema's, else every count)",
    )
    ro.add_argument(
        "--table",
        action="store_true",
        help="with --schema: print the measured count at every row the schema lists, a contract's served-experts "
        "table (MoeSortedRoutesDistribution's active, looked up by rows), and fail on a row with none",
    )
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
    n.add_argument(
        "--rows",
        default="",
        help="the rows a call sees at each served concurrency (survey's: requests x verify tokens), comma-separated: "
        "each adds the listed workload nearest it (a framework swaps a baseline's kernels by rows), and a stand-in "
        "where none is listed",
    )
    n.add_argument(
        "--recipe",
        type=Path,
        help="with --conc, --rows from the recipe: each concurrency x the tokens a request's verify reads (its "
        "speculative config's drafts and the token they extend; 1 without one)",
    )
    n.add_argument("--conc", default="", help="the daily concurrencies, comma-separated, for --recipe")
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
    o.add_argument(
        "--axis",
        default="",
        help="the var axis (default: the only one, else the one the file varies, else n_tokens, batch or m)",
    )
    o.add_argument(
        "--set",
        action="append",
        default=[],
        help="AXIS=EXPR: every row with this other axis at EXPR of the row's axes (Kimi-K3's MLA decode at "
        "serving's keys: n_indices=1100*batch, n_offsets=batch+1); timings only, no listing reads them",
    )
    o.add_argument(
        "--past-range",
        action="store_true",
        help="run committed kernels at rows past those their files list (they can fault the GPU there)",
    )
    o.add_argument(
        "--against-baseline",
        action="store_true",
        help="check each contender against the op's baseline by the contract's bounds also where the baseline does "
        "not say it is the framework's own call (framework_call)",
    )
    o.add_argument(
        "--start-accuracy",
        default="",
        help="a forge run's start_accuracy.json (the starting kernel's margins): a contender's margin against the "
        "reference under half of its is named; by default one in the working directory, beside --schema or beside a "
        "--kernel directory",
    )
    o.add_argument("--trials", type=int, default=2)
    o.add_argument(
        "--repeat", type=int, default=1, help="read both clocks this many times, contenders in turn"
    )
    o.add_argument(
        "--start",
        default="",
        help="this run's start, each contender's gain read against it: a --kernel directory, 'incumbent' (the "
        "default where the schema has a kernel) or an --also file's name; where it does not build, no ratio "
        "between candidates is printed",
    )
    o.add_argument("--no-replay", action="store_true")
    o.add_argument(
        "--inputs",
        default="",
        help="time each row on serving's own inputs: a capture directory (capture/sitecustomize.py, FK_CAPTURE) "
        "or a forge task's served_inputs.pt, several comma-separated (a row takes every one's calls); a capture "
        "without the sort of its routes a contract now takes is given that sort",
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
        "--beside",
        default="",
        metavar="MODULE:FUNCTION",
        help="the concurrent clock too: each contender's call with the work the framework runs beside it on another "
        "stream (FUNCTION(a row's axes, the device) -> a closure launching it once; MODULE may be FILE.py), fork to "
        "join and the add in one CUDA graph",
    )
    o.add_argument(
        "--beside-baseline-only",
        action="store_true",
        help="with --beside: the companion beside the baseline's call only, every other contender's call alone on "
        "that clock (a fused op that runs that work itself, against the baseline's segment beside it)",
    )
    add_cold(o)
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
    rp = sub.add_parser(
        "replay",
        help="a framework function's captured calls (serve_trace --calls) timed on one GPU, and what its gathers read",
    )
    rp.add_argument("dir", type=Path, help="the directory serve_trace.sh --calls wrote")
    rp.add_argument("--function", default="", help="module:name to call (default: the captured one)")
    rp.add_argument("--rows", default="", help="row counts to replay, comma-separated (default: all)")
    rp.add_argument(
        "--gather",
        default="",
        help="INDEX:POOL[,INDEX:POOL...]: an index argument and the pool it gathers rows of",
    )
    rp.add_argument(
        "--same-rows",
        default="",
        help="INDEX:L: each call again with each request's L rows reading its first row's entries of INDEX (a "
        "request's rows sharing the most pages): no faster, a shared-read skeleton cannot gain",
    )
    rp.add_argument("--iters", type=int, default=30)
    rp.add_argument("--warm", action="store_true", help="no cache flush before each call")
    up = sub.add_parser(
        "upstream",
        help="a model package's gated paths (kernel_config flags) and the refusals that keep a recipe off them (CPU)",
    )
    up.add_argument(
        "--src", required=True, help="the framework's package directory for the model (from its image)"
    )
    up.add_argument(
        "--served-command", default="", help="the served recipe's command line: which flags it passes"
    )
    ht = sub.add_parser("hits", help="the experts a MoE call reads in serving, from captured calls (CPU)")
    ht.add_argument("--inputs", default="", help="a capture directory (serve_trace.sh --capture)")
    ht.add_argument(
        "--calls", default="", help="a framework function's captured calls (serve_trace.sh --calls)"
    )
    ht.add_argument(
        "--shared",
        default="",
        metavar="INDEX[,TABLE]",
        help="with --calls: the pages a call reads, all and distinct, a request's rows sharing them (INDEX's ids "
        "[..., rows, k], through TABLE, whose rows are the requests): triage --shared-reads reads it",
    )
    ht.add_argument("--contract", default="", help="a regular expression on contract ids")
    ht.add_argument("--axis", default="", help="the row axis (default: the point's first)")
    ht.add_argument("--top-k", type=int, default=None, help="when the call does not carry it")
    ht.add_argument(
        "--lengths", action="store_true", help="an attention op: the keys a row reads, not experts"
    )
    pr = sub.add_parser(
        "price",
        help="each concurrency's step against the bytes the model must move, line by line: what is left to take",
    )
    pr.add_argument(
        "--level",
        nargs="+",
        required=True,
        metavar="C:ROWS:STEP_MS:TRACE",
        help="a concurrency, the rows a call sees, its served step (empty: the trace's) and one rank's trace",
    )
    pr.add_argument("--model", type=Path, required=True, help="the checkpoint: config.json and safetensors")
    pr.add_argument("--tp", type=int, required=True, help="the ranks the weights are split over")
    pr.add_argument("--catalogue", type=Path, help="kinds, segments and lines tables")
    pr.add_argument(
        "--hits",
        type=Path,
        help="`fuse_kernel hits` output, or JSON {experts a layer: {rows: experts read}} (main model and draft)",
    )
    pr.add_argument(
        "--attention-mb",
        type=float,
        help="MB of KV (and index) a request reads a step on a rank, all layers (default: estimated from config)",
    )
    pr.add_argument("--context", type=int, default=0, help="tokens a request attends to (default 8192)")
    pr.add_argument("--ceiling", type=float, default=0.0, help="TB/s a card reads (default 6.2, measured)")
    pr.add_argument("--efficiency", type=float, default=0.0, help="share of it a served stream reaches (0.8)")
    pr.add_argument(
        "--gather-efficiency",
        type=float,
        default=0.0,
        help="share of it an attention's KV gathers reach (0.5, assumed)",
    )
    pr.add_argument(
        "--claimed",
        type=Path,
        help="JSON {pattern on a kernel family name: who has it (an open change, another team)}: listed apart, and "
        "the lines to open judged on the room left without them",
    )
    pr.add_argument(
        "--served",
        nargs="+",
        metavar="C:RESULT[:SERVER_LOG]",
        help="a level's served pass (the client's result JSON; the server log for the acceptance length): the share "
        "of its wall the decode steps take, and each bound at the wall as well as a decode step",
    )
    pr.add_argument("--phase", default="decode")
    pr.add_argument("--out", type=Path, help="c<C>/price.{txt,json}, price.txt and floors.json here")
    ss = sub.add_parser(
        "stress", help="a kernel's calls on dirty scratch, graph replays, CU-masked and paired streams (GPU)"
    )
    ss.add_argument("--schema", required=True, help="a committed kernel of the scenario (stressed too)")
    ss.add_argument("--kernel", default="", help="candidate directories, comma-separated")
    ss.add_argument("--axis", required=True)
    ss.add_argument("--rows", required=True, help="values of the axis, comma-separated")
    ss.add_argument("--eager", type=int, default=200)
    ss.add_argument("--json", default="", help="append one record a row and contender: its stress verdict")
    ss.add_argument(
        "--axes",
        default="",
        help="JSON {row: the row's axes}: the points opcheck timed (its --set, the files' co-varying axes); "
        "else a row's own file's, or the first workload's with the row changed",
    )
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
    add_cold(sw)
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
    gp.add_argument("--also-json", type=Path, help="those objects to this file too, beside the table")
    gp.add_argument(
        "--raw", action="store_true", help="under each site, one raw kernel name its family stands for"
    )
    gp.add_argument(
        "--book",
        type=Path,
        help="a checkout with the kernel optimization book: floors of served schemas (default: --tree when it has it)",
    )
    gp.add_argument("--tree", type=Path, help="the checkout the server ran: where its schema files are")
    gp.add_argument(
        "--shepherd",
        type=float,
        metavar="PERCENT",
        help="print shepherd's manual strategy: the schemas of provider op sites with PERCENT of the step to take",
    )
    gp.add_argument(
        "--opcheck",
        type=Path,
        nargs="+",
        default=[],
        help="opcheck --json records: a coverage site no committed file serves right and faster reads `no kernel`",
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
    pc.add_argument("--bs", default="", help="LO-HI requests a step (a window that also held other steps)")
    pc.add_argument(
        "--step-ms",
        type=float,
        help="the served step without profiler windows: decides who paces a step whose graph launch is long",
    )
    rc = sub.add_parser(
        "route-check",
        help="every route a tree declares for the installed framework, against the framework's own function (CPU)",
    )
    rc.add_argument("--framework", choices=("vllm", "sglang"), required=True)
    g = sub.add_parser("listing", help="what a scenario's workload lists miss, from opcheck --json records")
    g.add_argument("records", nargs="+", type=Path)
    ad = sub.add_parser(
        "adopt",
        help="a kernel variant (sweep's, or edited by hand) as a schema file beside the committed one",
    )
    ad.add_argument("--schema", required=True, help="the committed file the variant came from")
    ad.add_argument("--kernel", required=True, help="the variant's directory of sources")
    ad.add_argument("--rows", default="", help="the rows the new file lists, comma-separated")
    ad.add_argument(
        "--workload",
        action="append",
        help="a workload's axes in full, a=v,b=w (repeat it), where other axes vary with the rows",
    )
    ad.add_argument(
        "--axis", default="", help="the row axis (default: the first of m, n_tokens, n_rows, batch)"
    )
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
        "scaffold", help="the files of a new op that replaces one framework function, from a spec or a trace"
    )
    f.add_argument(
        "spec", type=Path, nargs="?", help="JSON: see fuse_kernel/scaffold.py (not with --from-trace)"
    )
    f.add_argument(
        "--source",
        type=Path,
        help="the framework's source root (the directory holding its top package); not with --whole-layer",
    )
    f.add_argument(
        "--whole-layer",
        type=Path,
        metavar="SPEC",
        help="a whole-layer launch's op package from its spec (fuse_kernel/scaffold_layer.py), no route yet",
    )
    f.add_argument(
        "--kernel-dir",
        type=Path,
        help="--whole-layer: where kernel.py and runtime.py go (the carried sources' directory)",
    )
    f.add_argument(
        "--aklr", type=Path, default=Path.cwd(), help="the AKLR checkout (default: the current directory)"
    )
    f.add_argument("--force", action="store_true", help="overwrite files that exist")
    f.add_argument(
        "--schemas-only",
        action="store_true",
        help="only the schemas, the package written and filled in already, nothing else rewritten: --whole-layer's "
        "of the spec's points and rows, the kernel --kernel-dir's sources (a carry rerun, a new row); a SPEC's, or "
        "--from-trace's from the spec in --out, the starting kernel's (the index inputs' distributions picked, an "
        "axis renamed in the contract); with --provider, the provider op's",
    )
    f.add_argument(
        "--provider",
        action="store_true",
        help="where a route would break the framework's hook rule (the kernel is of a library AKLR has a provider "
        "for, aiter): the library's function as an op of AKLR's provider for it, under aklr/plugins/<library>/"
        "provider/<--package or contract>: contract, reference stub, baseline (the library's function as the "
        "framework calls it), api, a selector stub where the library's plugin interface routes it, the schemas; no "
        "route. With --from-trace or a SPEC it wrote",
    )
    t = f.add_argument_group("--from-trace: the spec and the starting kernel from a served trace")
    t.add_argument(
        "--from-trace",
        nargs="+",
        metavar="TRACE",
        help="one rank's traces of the served model (a concurrency each), or survey's gaps.jsonl with --rows",
    )
    t.add_argument("--kernel", help="the kernel family the op takes over (gaps' family, or the trace's name)")
    t.add_argument("--contract", help="the new contract's name (the id is <name>@1.0)")
    t.add_argument(
        "--package",
        default="",
        help="under aklr/plugins/<framework>/ (default layers/<contract>); --provider: the op's package name "
        "(default the contract's)",
    )
    t.add_argument("--description", default="", help="what the op computes (default: a placeholder to write)")
    t.add_argument(
        "--caller", default="", help="the framework function to route in, where the trace cannot tell"
    )
    t.add_argument(
        "--calls", type=Path, help="the function's served calls (fk-calls/1: a capture's, by hand)"
    )
    t.add_argument(
        "--source-extra",
        action="append",
        default=[],
        metavar="PKG=DIR",
        help="another package's source tree (a kernel library the framework calls, at the commit served): its "
        "kernel is followed up to the framework function calling into it, and carried; repeatable",
    )
    t.add_argument(
        "--model", default="", help="the model's key: its adapter (fuse_kernel/adapters/) gives the calls"
    )
    t.add_argument("--config", type=Path, help="the model's config.json, for its adapter")
    t.add_argument("--tp", type=int, default=1, help="tensor parallelism served, for the adapter")
    t.add_argument(
        "--rows", default="", help="the rows a call sees, one a trace in order (default: the trace's)"
    )
    t.add_argument(
        "--versions", default="", help="framework releases the routes are for (default: the tree's)"
    )
    t.add_argument("--framework", default="", help="vllm or sglang (default: from the trace's steps)")
    t.add_argument("--phase", default="decode", help="the steps the site is read from")
    t.add_argument("--author", default="", help="the schemas' author")
    t.add_argument(
        "--out", type=Path, help="where spec.json and kernel/kernel.py go (default ./scaffold-<contract>)"
    )
    t.add_argument(
        "--dry-run", action="store_true", help="the spec and the kernel only: no package, no schemas"
    )
    t.add_argument(
        "--hook-only",
        action="store_true",
        help="the route chosen and judged by the framework hook's rule, and the neighbours an op could fuse where it "
        "breaks it; no shapes needed, nothing written (exit 0: the route keeps the rule, 3: it breaks it)",
    )
    cr = sub.add_parser(
        "carry",
        help="a framework's kernel package flattened into one directory of schema sources; their audit (CPU)",
    )
    cr.add_argument("--package", type=Path, help="the package's directory in the framework's source tree")
    cr.add_argument(
        "--entry",
        action="append",
        default=[],
        help="a module the kernel starts from, its path in the package (layer.py); repeat for more",
    )
    cr.add_argument(
        "--replacements",
        type=Path,
        help="JSON or YAML: entries, renames, added files and the exact replacements (fuse_kernel/carry_package.py)",
    )
    cr.add_argument("--out", type=Path, help="the directory the flattened sources go to")
    cr.add_argument(
        "--manifest", type=Path, help="the manifest (default: <out>.carry.json beside the directory)"
    )
    cr.add_argument("--target", default="", help="what the files are carried for, in their notices")
    cr.add_argument("--force", action="store_true", help="overwrite files in --out no carry wrote")
    cr.add_argument(
        "--audit",
        nargs="?",
        const="",
        metavar="DIR",
        help="audit a directory of sources against AKLR's kernel rules (default: --out, after the carry)",
    )
    cr.add_argument(
        "--entry-point", default="kernel.py::run", help="the audit's entry (a schema's entry_point)"
    )
    cr.add_argument(
        "--contract", default="", help="the audit: a registered contract id, for its tensors and call keys"
    )
    cr.add_argument(
        "--schema",
        default="",
        help="the audit: a schema file of the scenario (a kernel-less one will do), for its own call keys, which "
        "leave out an optional attr it does not set and the inputs that attr governs; its contract's tensors",
    )
    dr = sub.add_parser(
        "daily-recipe",
        help="a model's daily e2e recipe from an InferenceX lane, its sources and deviations in its notes (CPU)",
    )
    from . import daily_recipe

    daily_recipe.add_arguments(dr)
    sa = sub.add_parser(
        "stages",
        help="a whole-layer kernel's time by stage from its own clock stamps, against the bandwidth ceiling",
    )
    from . import skeleton, stages, triage

    stages.add_arguments(sa)
    tg = sub.add_parser(
        "triage",
        help="a whole-layer kernel's losses from its stages (and a forge run's rounds): structure, tune or side "
        "branch, and whether to write a skeleton by hand (CPU)",
    )
    triage.add_arguments(tg)
    sk = sub.add_parser(
        "skeleton",
        help="a hand-written start for forge: new (from a triage item), check (is it ready), handoff (forge's "
        "before_loop.sh) (CPU)",
    )
    skeleton.add_arguments(sk)
    args = parser.parse_args(argv)
    if args.command == "stages":
        return stages.run(args)
    if args.command == "daily-recipe":
        return daily_recipe.run(args)
    if args.command == "triage":
        return triage.run(args)
    if args.command == "skeleton":
        return skeleton.run(args)
    if args.command == "scaffold":
        return _scaffold(args)
    if args.command == "carry":
        from . import carry_package

        return carry_package.run(args)
    if args.command == "diff":
        return _diff(args)
    if args.command == "census":
        from . import census

        return census.run(args)
    if args.command == "stretch":
        from . import segments

        steps = _steps(args.traces, args.phase, args.stage, args.bs)
        if not steps:
            _no_steps(args.traces, args.phase, args.bs)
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
            _no_steps(args.traces, args.phase, args.bs)
            return 1
        known = chains.catalogue(json.loads(args.catalogue.read_text())["kernels"]) if args.catalogue else ()
        cut = chains.collectives(known)
        survey = chains.survey(steps, collective=cut)
        found = segments.seams(steps, survey, cut, args.before, args.after)
        print(segments.render_seams(found, survey, args.top))
        return 0
    if args.command == "pace":
        from . import pace

        names, occupancies, calls, per_rank, hosts, waited = [], [], [], [], [], []
        lo, hi = _bs_range(args.bs)
        # collectives by name only: a catalogue's collective entries, which cut a step for segments and gaps, include
        # whole-layer kernels with an all-reduce inside (Kimi-K3 vLLM's k3_mono), mostly work: read as waiting, they
        # made 1 request's step 76% collectives where 66% is work
        collective = chains.COLLECTIVE
        for path in args.traces:
            events = trace.load_events(path)
            steps = [
                s
                for s in trace.analyse(events, path).steps
                if s.phase == args.phase
                and s.stage == (args.stage or s.stage)
                and (args.stage or s.stage != "DRAFT")
                and len(s.activities) > 1
                and lo <= s.bs <= hi
            ]
            names.append(Path(path).name)
            occupancies.append(pace.occupancy([s.activities for s in steps], collective))
            calls.append(
                pace.host_calls(events, [(s.cpu_start, s.cpu_end) for s in steps], trace.RUNTIME_CATS)
            )
            per_rank.append([s.activities for s in steps])
            spans = [(s.cpu_end - s.cpu_start) / 1e3 for s in steps if s.cpu_end > s.cpu_start]
            hosts.append(statistics.median(spans) if spans else None)
            waited.append(pace.waits([s.activities for s in steps]))
        synced = pace.sync(per_rank, collective) if len(per_rank) > 1 else None
        print(pace.render(names, occupancies, calls, synced, args.step_ms, hosts, waited))
        return 0
    if args.command == "segments":
        from . import segments

        steps = _steps(args.traces, args.phase, args.stage, args.bs)
        if not steps:
            _no_steps(args.traces, args.phase, args.bs)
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
            _no_steps(args.traces, args.phase, args.bs)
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
        if log and not any(
            "[aklr op]" in line for line in log
        ):  # every framework kernel below reads as a new op
            from .served import diagnose

            for line in diagnose(log):
                print(f"(!) {line.strip()}", file=sys.stderr)
        owners = segments.owners(census, segments.framework_of(log))
        served = gaps.served_files(log)
        if absent := gaps.served_not_in_tree(served, args.tree or Path.cwd()):
            print(
                f"(!) {len(absent)} of the {len(served)} kernels the log served are in no schema file under "
                f"{args.tree or Path.cwd()} ({', '.join(sorted(set(absent.values())))}): not the checkout the "
                "server ran, so their sites read no owner; --tree takes that checkout",
                file=sys.stderr,
            )
        if idle := gaps.never_served(log):
            print(
                f"(!) {len(idle)} ops never served in this run for want of what the tree holds: "
                + ", ".join(f"{c} ({'/'.join(r)})" for c, r in idle.items())
                + ": their sites run the framework's kernels (validate them into AKLR_MEASURED_DIR, or a tree with "
                "their measured values)",
                file=sys.stderr,
            )
        # the book ships with AKLR: the tree the server ran has it (Kimi-K3 SGLang's gemm sites, 3.5% of the step
        # floorless without it)
        from . import gaps

        shelf = gaps.roofline(args.tree) if args.tree else None
        book_dir = args.book or (args.tree if shelf else None)
        if args.book and not gaps.roofline(args.book):
            print(
                f"(!) --book {args.book}: no kernel_book/roofline.py there: no book floors",
                file=sys.stderr,
            )
        elif book_dir and not args.tree:
            print("(!) --book needs --tree (where the served schemas are): no book floors", file=sys.stderr)
        found = gaps.gaps(
            survey,
            owners,
            args.rows,
            book.get("floors", {}),
            step_us,
            serving,
            gaps.schema_files(census, segments.framework_of(log)),
            served,
            book_dir,
            args.tree,
            gaps.served_points(log),
            _bs_range(args.bs)[1]
            if args.bs
            else None,  # the requests a step: the range's top, its concurrency
            gaps.baselines_at(census, segments.framework_of(log)),
        )
        requests = _bs_range(args.bs)[1] if args.bs else None
        if not args.census:
            # with no census nothing says which op launches a kernel: "new op" would be a guess
            found = [dc_replace(g, who="no census") if g.who == "new op" else g for g in found]
            print(
                "no --census: who runs a site reads `no census` (fuse_kernel census names the ops)",
                file=sys.stderr,
            )
        found = gaps.with_unmeasured(found, log)
        if args.opcheck:
            from . import opcheck

            records = opcheck.settle(
                [
                    json.loads(line)
                    for f in args.opcheck
                    for line in f.read_text().splitlines()
                    if line.strip()
                ]
            )
            found = gaps.with_opcheck(found, log, records, args.rows, requests)
        if note := gaps.rows_check(gaps.served_points(log), args.rows, requests):
            print(note, file=sys.stderr)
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
        # an op over several ranks the census skips by design ("skipped: 8 ranks"): censusing its directory again
        # adds nothing (Kimi-K3 vLLM's layer_post and latent_moe_tail)
        multi = set()
        for line in census:
            if line.strip() and "ranks" in str((record := json.loads(line)).get("skipped", "")):
                multi.add(record.get("contract", "").split("@")[0])
        skipped = [c for c in missing if c.split("@")[0] in multi]
        missing = [c for c in missing if c not in skipped]
        if missing and args.census:  # with no census at all its own line says so
            print(
                f"the census covers no schema of {len(missing)} contracts the run served ({', '.join(missing[:6])}"
                f"{', ...' if len(missing) > 6 else ''}): their kernels read as nobody's; census their directories",
                file=sys.stderr,
            )
        if skipped:
            print(
                f"{len(skipped)} served contracts run over several ranks, which the census skips ({', '.join(skipped[:6])}): "
                "their kernels read as nobody's; name them from the trace (their launches between the collectives) or "
                "the op's source",
                file=sys.stderr,
            )
        idle = gaps.unmatched_floors(
            {g.site for g in found}, book.get("floors", {}), {g.site: g.raw for g in found}
        )
        if idle:
            # a floor whose family these steps launch elsewhere was keyed by other neighbours (worth widening); one
            # whose family they do not launch is another row count's kernel (Kimi-K3's _m128_* at 1 request), or
            # another build's
            import re

            families = {g.family for g in found}

            def launched(pattern: str) -> bool:
                part = pattern.split(">")[1] if ">" in pattern else pattern
                return (
                    bool(part)
                    and not pattern.startswith("raw:")
                    and any(re.search(part, f) for f in families)
                )

            elsewhere = [f for f in idle if launched(f)]
            absent = [f for f in idle if f not in elsewhere]
            if elsewhere:
                print(
                    f"{len(elsewhere)} floors match no site, their family launched here between other kernels "
                    "(widen their neighbours if the shape is the same): " + "; ".join(elsewhere[:6]),
                    file=sys.stderr,
                )
            if absent:
                print(
                    f"{len(absent)} floors are for kernels these steps do not launch (another row count's, or "
                    "another build's): " + "; ".join(absent[:6]),
                    file=sys.stderr,
                )
        if args.also_json:  # survey's table across the concurrencies reads these
            args.also_json.write_text("".join(json.dumps(gaps.as_json(g)) + "\n" for g in found))
        if args.by_family:
            print("family | calls/step | share | gap (floored sites) | share with a floor | who | ops")
            for f in gaps.by_family(found)[: args.top]:
                print(
                    f"{f['family'][:48]} | {f['calls']:.1f} | {100 * f['share']:.2f}% | {100 * f['gap']:.2f}% | "
                    f"{100 * f['floored']:.2f}% | {'/'.join(sorted(f['who']))} | {', '.join(sorted(f['ops']))[:60]}"
                )
            return 0
        if survey.stalled:  # a stalled window: its steps were left out, and the ranking says so first
            print(survey.stall_note(), file=sys.stderr if args.json else sys.stdout)
        if args.shepherd is not None:  # the table first: the shepherd lines name only provider sites
            print(gaps.render(found, step_us or survey.step_us, args.rows, args.top))
            print(gaps.shepherd(found, args.rows, args.shepherd / 100))
        elif args.json:
            for g in found:
                print(json.dumps(gaps.as_json(g)))
        else:
            raw = gaps.raw_names(steps) if args.raw else None
            print(gaps.render(found, step_us or survey.step_us, args.rows, args.top, raw))
        return 0
    if args.command == "adopt":
        from . import adopt

        return adopt.run(args)
    if args.command == "relist":
        from . import relist

        return relist.run(args)
    if args.command == "route-check":
        from . import route_check

        return route_check.main(args.framework)
    if args.command == "listing":
        from . import opcheck

        records = opcheck.settle(
            [json.loads(line) for path in args.records for line in path.read_text().splitlines() if line]
        )
        for record in records:
            if "process died running it" in str(record.get("right")):
                print(
                    f"(!) {record['right'][12:]}: {record['contender']} at {record['row']} ({record['scenario']})"
                )
        for scenario in sorted({r["scenario"] for r in records}):
            print(scenario)
            opcheck.print_listing([r for r in records if r["scenario"] == scenario])
        return 0
    if args.command == "rescenario":
        from . import rescenario

        return rescenario.run(args)
    if args.command == "price":
        return _price(args)
    if args.command == "upstream":
        from . import upstream

        return upstream.run(args)
    if args.command == "replay":
        from . import replay

        pairs = [tuple(p.split(":", 1)) for p in args.gather.split(",") if ":" in p]
        wanted = {int(r) for r in args.rows.split(",") if r.strip()} or None
        index, _, per = args.same_rows.partition(":")
        same = (index, int(per)) if index and per else None
        results = replay.run(args.dir, args.function or None, wanted, pairs, args.iters, args.warm, same)
        print(replay.render(results, args.warm))
        return 0 if results else 1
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
    if args.command == "routes":
        from . import routes

        wanted = {int(r) for r in args.rows.split(",") if r.strip()} or None
        if args.steady:
            data, notes = routes.steady(args.dir)
        else:
            data, notes = routes.load(args.dir), {}
        rows = routes.summary(data, wanted, args.calls)
        print(routes.render(rows, args.per_layer))
        if notes:
            print(routes.render_steady(notes, {(r["experts"], r["rows"]) for r in rows}))
        if args.json:
            args.json.write_text(json.dumps(rows, indent=1, default=str))
        # the widths a hits file must measure: the daily concurrencies' rows and an op's listed widths
        per_request = routes.rows_a_request(json.loads(args.recipe.read_text())) if args.recipe else 1
        concs = [int(c) for c in args.conc.split(",") if c.strip()]
        listed = {int(w) for w in args.widths.split(",") if w.strip()}
        experts = {args.experts} if args.experts else set()
        for path in filter(None, args.schema.split(",")):
            count, widths = routes.schema_rows(Path(path))
            listed |= widths
            if count and not args.experts:
                experts.add(count)
        experts = experts or {e for e, _ in data}
        expected = (
            {e: routes.expected_widths(per_request, concs, listed) for e in experts}
            if concs or listed
            else {}
        )
        found = routes.hits(rows, data, expected, notes, args.calls, per_request)
        gaps_left = routes.missing(found)
        for line in gaps_left:
            print(line)
        if args.hits:
            args.hits.write_text(json.dumps(found, indent=1))
        if args.table:
            if not args.schema:
                print("--table takes --schema (the rows its table is for)", file=sys.stderr)
                return 2
            for e in sorted(experts):
                listed_rows = set().union(
                    *(routes.schema_rows(Path(f))[1] for f in filter(None, args.schema.split(",")))
                )
                counts, unmeasured = routes.table(found, e, listed_rows)
                print(f"served experts measured at the schema's rows, {e} experts: {counts}")
                if unmeasured:
                    print(f"(!) no measured count at {unmeasured}: capture them; a table fills in none")
                    return 1
        return 0 if rows and not gaps_left else 1

    steps = _steps(args.traces, args.phase, args.stage, args.bs)
    if not steps:
        _no_steps(args.traces, args.phase, args.bs)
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

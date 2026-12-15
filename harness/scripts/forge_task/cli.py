# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Turn one kernel-less AKLR schema into a KernelForge task, and put the kernel a task ends with back into AKLR.
KernelForge runs the task itself; see README.md."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path

from . import served, workspace
from .schema import SchemaError, family, find, keep_rows, load

# The checkout this file is in: <root>/harness/scripts/forge_task/cli.py.
DEFAULT_AKLR_ROOT = Path(__file__).resolve().parents[3]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python harness/scripts/forge_task")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser(
        "prepare",
        help="write the task: workspace, driver, brief, anchor, KernelForge's commands",
    )
    which = prepare.add_mutually_exclusive_group(required=True)
    which.add_argument(
        "--schema",
        action="append",
        help="name of a kernel-less schema in --aklr-root; again for each schema of a family the kernel is scored "
        "on together (one contract at several shapes)",
    )
    which.add_argument(
        "--schema-file",
        type=Path,
        action="append",
        help="a kernel-less schema file; again for each schema of a family",
    )
    prepare.add_argument(
        "--aklr-root",
        type=Path,
        default=DEFAULT_AKLR_ROOT,
        help="the AKLR checkout the driver validates in; nobody else may work in it",
    )
    prepare.add_argument(
        "--run-dir",
        type=Path,
        help="an empty directory for the task (default: ./aklr-runs/<schema>-<time>)",
    )
    prepare.add_argument(
        "--starting-kernel",
        type=Path,
        help="kernel.py to start from, or a directory whose *.py files, kernel.py among them, are the kernel's "
        "modules; a plain gemm schema defaults to torch, any other needs one",
    )
    prepare.add_argument("--kernel-backend", choices=("flydsl", "triton", "gluon"), default="flydsl")
    prepare.add_argument(
        "--rows",
        default="",
        help="hold the task to the workloads at these values of the schema's row axis, comma-separated (a brief's "
        "first step; the next step a task of its own, from this one's kernel)",
    )
    prepare.add_argument(
        "--why-not-flydsl",
        default="",
        help="with another --kernel-backend: why not FlyDSL (the FlyDSL feature the kernel needs and FlyDSL lacks); "
        "the brief carries it, and a run in another backend without it is refused",
    )
    prepare.add_argument("--gpu-target", default="gfx950")
    prepare.add_argument(
        "--anchor",
        choices=("baseline", "start"),
        default="baseline",
        help="score against AKLR's baseline (default) or the starting kernel",
    )
    prepare.add_argument(
        "--served-routes",
        type=Path,
        help="a route capture (ids/e<experts>_k<top_k>/r<rows>/): time a routed call on serving's routes, each "
        "workload on --served-sets of them; the anchor is then the starting kernel",
    )
    prepare.add_argument("--served-sets", type=int, default=6, help="served sets a workload (default 6)")
    prepare.add_argument(
        "--max-launches",
        type=int,
        default=0,
        help="the kernels one call of a candidate may launch (counted from a graph of one call): one over it is not "
        "correct, so a structural change a brief asks for (one launch) is the task, not advice (default 0: any)",
    )
    prepare.add_argument(
        "--no-baseline-gate",
        dest="baseline_gate",
        action="store_false",
        help="leave a candidate's verdict to validate's reference alone: no check against the op's baseline (the "
        "framework's own code) by the contract's bounds (for an op whose baseline is not serving's path)",
    )
    prepare.add_argument(
        "--allow-nondeterministic",
        action="store_true",
        help="hold no candidate to the starting kernel's bits (a split-K by atomic adds the start did not have): "
        "bits that differ between runs on the same inputs pass, as opcheck's stress passes them with no incumbent; "
        "by default bits that differ where the start's held are not correct, and where the start's differ too a row "
        "further from the first run than the start's worst by opcheck's SPREAD_DB (3 dB now)",
    )
    prepare.add_argument(
        "--no-slice-gate",
        dest="slice_gate",
        action="store_false",
        help="say each bounded tensor's worst row (and head) without judging it: by default a slice past the "
        "contract's bound is not correct",
    )
    prepare.add_argument(
        "--slice-drift-db",
        type=float,
        default=3.0,
        help="under an SQNR bound, a candidate whose worst row (or head) reads this many dB further under the whole "
        "tensor than the starting kernel's is not correct (default 3: a forged draft attention's race read its bad "
        "rows about 10 dB under the whole, its correct versions 0.6-0.7 dB at most, and 3 dB caught all 62 racing "
        "batches, no correct one; 0: off; --no-slice-gate turns it off too)",
    )
    prepare.add_argument(
        "--served-hits",
        type=Path,
        help="JSON {experts: {rows: entry}} (fuse_kernel routes --hits): routes drawn to the distinct experts "
        "measured at a workload's rows where the capture has none; a workload measured by neither stops prepare",
    )
    prepare.add_argument(
        "--served-maker",
        metavar="MODULE:FUNCTION",
        help="the op's own maker of serving's inputs, `package.module:function` importable from --aklr-root or "
        "`file.py:function`: called as function(schema, workload, sets) a workload, it returns the sets, each "
        "{input: tensor} (every rank's) or a list of one such dict a rank; the anchor is then the starting kernel",
    )

    publish = commands.add_parser("publish", help="write the task's kernel.py into the AKLR checkout")
    publish.add_argument("run_dir", type=Path)
    return parser


def _prepare(args: argparse.Namespace) -> int:
    aklr_root = args.aklr_root.resolve()
    # FlyDSL is the default backend: a forge in another backend says why, and its brief carries the reason
    if args.kernel_backend != "flydsl" and not args.why_not_flydsl.strip():
        print(
            f"error: a forge in {args.kernel_backend} says why not FlyDSL: --why-not-flydsl '<the FlyDSL feature the "
            "kernel needs and FlyDSL lacks>' (the launcher's FORGE_WHY_NOT_FLYDSL)",
            file=sys.stderr,
        )
        return 2
    if args.served_maker and (args.served_routes or args.served_hits):
        print(
            "error: --served-maker makes the served inputs; give no --served-routes or --served-hits",
            file=sys.stderr,
        )
        return 2
    try:
        paths = args.schema_file or [find(aklr_root, name) for name in args.schema]
        schemas = family([load(path) for path in paths])
        if args.rows:
            schemas = [keep_rows(each, [int(row) for row in args.rows.split(",")]) for each in schemas]
        schema = schemas[0]
        starting_kernel = (
            workspace.read_starting_kernel(args.starting_kernel)
            if args.starting_kernel
            else workspace.builtin_starting_kernel(schema, aklr_root)
        )
        stamp = time.strftime("%Y%m%d_%H%M%S")
        payload = None
        if args.served_routes or args.served_hits or args.served_maker:
            hits = json.loads(args.served_hits.read_text()) if args.served_hits else None
            payload, missing = {"inputs": {}, "source": {}}, []
            # each schema's sets, keyed as the driver names its cases: <schema>/<workload> in a family
            for each in schemas:
                if args.served_maker:
                    part, lines = served.made(each, args.served_maker, aklr_root, args.served_sets)
                else:
                    part, lines = served.build(each, args.served_routes, args.served_sets, hits)
                prefix = f"{each.name}/" if len(schemas) > 1 else ""
                for key in ("inputs", "source"):
                    payload[key].update({prefix + case: value for case, value in part[key].items()})
                payload.update({k: v for k, v in part.items() if k not in ("inputs", "source")})
                missing += [
                    f"{prefix}{line}" if prefix and not line.startswith(each.name) else line for line in lines
                ]
            for line in missing:
                print(f"served: {line}", file=sys.stderr)
            if missing and not args.served_maker:
                # a workload's served routes are measured at its own rows or not served: no count filled in
                print(
                    f"error: {len(missing)} workloads with no served routes measured at their rows (above)",
                    file=sys.stderr,
                )
                return 2
            if not payload["inputs"]:
                print("error: no served inputs for any workload", file=sys.stderr)
                return 2
            for case, how in payload["source"].items():
                print(f"served: {case}: {how}")
            if args.anchor == "baseline":
                # AKLR's baseline is timed on the contract's draw: the served sets are scored against the start
                print("served: the anchor is the starting kernel, timed on the same served sets")
                args.anchor = "start"
        family_tag = f"+{len(schemas) - 1}" if len(schemas) > 1 else ""
        run = workspace.materialize(
            schemas,
            args.run_dir or Path.cwd() / "aklr-runs" / f"{schema.name}{family_tag}-{stamp}",
            aklr_root=aklr_root,
            language=args.kernel_backend,
            why_not_flydsl=args.why_not_flydsl.strip(),
            starting_kernel=starting_kernel,
            anchor=args.anchor,
            served=payload,
            max_launches=args.max_launches,
            baseline_gate=args.baseline_gate,
            allow_nondeterministic=args.allow_nondeterministic,
            slice_gate=args.slice_gate,
            slice_drift_db=args.slice_drift_db,
        )
        workspace.check_starting_kernel(run)
        anchored = args.anchor == "baseline"
        if anchored:
            workspace.write_baseline(run)
    except (
        SchemaError,
        FileExistsError,
        served.MakerError,
        workspace.StartingKernelError,
        workspace.AnchorError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    workspace.commit(run)
    start, resume = workspace.forge_loop_commands(
        run,
        aklr_root=aklr_root,
        language=args.kernel_backend,
        gpu_target=args.gpu_target,
        anchored=anchored,
    )
    workspace.write_script(run.start_script, start)
    workspace.write_script(run.resume_script, resume)
    workloads = sum(len(each.workloads) for each in schemas)
    print(
        f"task: {run.root} ({workloads} workloads"
        + (f", {len(schemas)} schemas)" if len(schemas) > 1 else ")")
    )
    print(f"KernelForge's command, also in {run.start_script}:")
    print(f"  {shlex.join(start)}")
    print(f"to resume it after an interruption: {run.resume_script}")
    return 0


def _publish(args: argparse.Namespace) -> int:
    run = workspace.Run.at(args.run_dir)
    if not run.driver.is_file():
        print(f"error: {run.root} holds no task", file=sys.stderr)
        return 2
    completed = workspace.run_driver(run, "--publish")
    if completed.returncode:
        sys.stderr.write(completed.stdout + completed.stderr)
        return completed.returncode
    paths = completed.stdout.split()
    for path in paths:
        print(f"published: {path}")
    print(
        f"next: python -m aklr export check && python -m aklr validate --base origin/main {' '.join(paths)}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    return _prepare(args) if args.command == "prepare" else _publish(args)

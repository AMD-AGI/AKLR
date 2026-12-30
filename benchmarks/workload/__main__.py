# SPDX-License-Identifier: MIT
"""Show, measure or profile a workload the benchmarks define, on chosen versions of AKLR."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from utils.gh import ConfigError

from workload import measure, profile, served
from workload.definition import Refused, load_grant, resolve, resolve_launch
from workload.session import Session
from workload.version import check_stack, load

EXIT_CODES = {"measured": 0, "served": 0, "captured": 0, "failed": 1, "refused": 2, "invalid": 3}


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def concurrencies(text: str) -> list[int]:
    return [positive_int(item) for item in text.split(",")]


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="python3 -m workload", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    for name, text in {
        "show": "print the definition, the server's launch and what may be changed; needs no GPU",
        "measure": "measure one or two versions in turn, and compare them",
        "profile": "capture the engine's profiler under the workload's load; measures nothing",
        "served": "list what AKLR serves of the workload, and what falls back",
    }.items():
        command = commands.add_parser(name, help=text, description=text)
        command.add_argument("--workload", required=True, help="<model>/<target>/<framework>/<workload>")
        command.add_argument("--concurrency", type=concurrencies, help="comma-separated; default all defined")
        command.add_argument(
            "--version",
            type=Path,
            action="append",
            default=[],
            required=name != "show",
            help="version file; a second one is compared with the first",
        )
        command.add_argument("--grant", type=Path, help="what the workload's owner allows to override")
        if name != "show":
            command.add_argument("--out", type=Path, required=True, help="a fresh directory")
            command.add_argument("--work", type=Path, help="default <out>/work")
            command.add_argument("--hub", type=Path, default=os.environ.get("HF_HUB_CACHE"))
        if name == "measure":
            command.add_argument("--repeats", type=positive_int, default=1, help="of every version")
        if name == "profile":
            command.add_argument(
                "--tracelens", type=Path, help="TraceLens checkout, for Triton kernels' shapes"
            )
            for phase, steps in profile.WINDOWS.items():
                command.add_argument(
                    f"--{phase}-steps", type=positive_int, default=steps, help=f"{phase} steps to capture"
                )
    return root


def show(args: argparse.Namespace, plan: dict, versions: list, grant: dict) -> None:
    """The launch keeps ${E2E_MODEL_PATH}, ${E2E_PORT} and ${WORK}, which are known once a server starts."""
    launches = {
        version.label: resolve_launch(plan, version.overrides, grant, version.env("${WORK}"))
        for version in versions
    }
    launches = launches or {"A": resolve_launch(plan, {}, grant, {})}
    shown = {
        "workload": args.workload,
        "definition": {key: value for key, value in plan.items() if key != "recipe"},
        "notes": plan["recipe"].get("notes"),
        "launch": launches["A"],
        **({"launch_b": launches["B"]} if "B" in launches else {}),
        "parameters": {"concurrency": plan["workloads"][0]["concurrency"], "overrides": grant},
    }
    print(json.dumps(shown, indent=1, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        plan = resolve(args.workload, args.concurrency)
        grant = load_grant(args.grant)
        if len(args.version) > (1 if args.command == "profile" else 2):
            raise Refused(f"{args.command} takes fewer versions than {len(args.version)}")
        versions = [load(path, label) for path, label in zip(args.version, "AB")]
        for version in versions:
            check_stack(version, plan)
        if args.command == "show":
            show(args, plan, versions, grant)
            return 0
        if args.command == "profile":
            profile.check_request(plan, args.tracelens)
        out = args.out.resolve()
        work = (args.work or out / "work").resolve()
        session = Session(args.command, args.workload, plan, versions, grant, out, work)
    except (Refused, ConfigError, OSError, ValueError, KeyError) as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return EXIT_CODES["refused"]
    bodies = {
        "measure": lambda session: measure.run(session, args.repeats),
        "profile": lambda session: profile.run(
            session,
            args.tracelens and args.tracelens.resolve(),
            {"prefill": args.prefill_steps, "decode": args.decode_steps},
        ),
        "served": served.run,
    }
    return EXIT_CODES[session.execute(args.hub, bodies[args.command])]


if __name__ == "__main__":
    sys.exit(main())

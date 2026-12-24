# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's commands:

python -m aklr evaluate: put kernels through tasks, write their results and reports, print the reports.
python -m aklr check: check that the plugins keep to their contracts, whether or not they have kernels.
python -m aklr aot: compile kernels ahead of time (build), tell what is compiled ahead (show).
"""

import argparse
import sys
from pathlib import Path

import torch

from aklr.core.kernel.build import AOT_DIR
from aklr.core.kernel.files import kernel_files
from aklr.core.platform.device import Arch, arch
from aklr.evaluation.report import report, write_results
from aklr.evaluation.runner import evaluate
from aklr.evaluation.tasks import TASKS, Task


def main() -> int:
    """Runs the command given and returns its exit code."""
    parser = argparse.ArgumentParser(prog="python -m aklr")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = commands.add_parser("evaluate", help="put kernels through tasks, write their results")
    _add_evaluate_arguments(evaluate_parser)
    commands.add_parser("check", help="check that the plugins keep to their contracts")
    aot_parser = commands.add_parser("aot", help="compile kernels ahead of time")
    aot_commands = aot_parser.add_subparsers(dest="aot_command", required=True)
    build_parser = aot_commands.add_parser("build", help="compile kernels, for an arch's artifacts")
    _add_aot_build_arguments(build_parser)
    aot_commands.add_parser("show", help="what is compiled ahead, and whether it can be used here")

    args = parser.parse_args()
    if args.command == "evaluate":
        return _evaluate(args, evaluate_parser)
    if args.command == "aot":
        return _aot_build(args, build_parser) if args.aot_command == "build" else _aot_show()
    return _check()


# ---- evaluate ----


def _add_evaluate_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--tasks", type=_tasks, default=",".join(TASKS), help="comma separated, run in order; all by default"
    )
    parser.add_argument(
        "--kernels",
        type=Path,
        nargs="+",
        help="kernel files or directories; by default every kernel for this machine's arch",
    )
    parser.add_argument("--devices", type=_devices, help="such as 4,5,6,7; all by default")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1, help="seeds drawn from --seed, each making inputs")
    parser.add_argument("--out", type=Path, required=True, help="where <id>.results.json, <id>.report.txt go")


def _tasks(text: str) -> list[Task]:
    names = text.split(",")
    unknown = [name for name in names if name not in TASKS]
    if unknown:
        raise argparse.ArgumentTypeError(f"no task {', '.join(unknown)}; there are {', '.join(TASKS)}")
    return [TASKS[name] for name in names]


def _devices(text: str) -> list[int]:
    try:
        return [int(device) for device in text.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is no list of devices, such as 4,5,6,7") from None


def _evaluate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """0 whatever the results are: they are in the files it writes."""
    devices = args.devices or list(range(torch.cuda.device_count()))
    on_gpu = any(task.needs_gpu for task in args.tasks)
    if on_gpu and not devices:
        parser.error("no GPU, which these tasks need")
    paths = kernel_files(args.kernels, arch(devices[0]) if on_gpu else None)
    if not paths:
        parser.error("no kernel file to evaluate")
    for results in evaluate(paths, args.tasks, devices, args.seed, args.repeats):
        write_results(results, args.out)
        print(report(results))  # noqa: T201 - the command prints its report to the terminal
    return 0


# ---- check ----


def _check() -> int:
    """1 if a check failed. One that cannot be made on this machine is no failure."""
    # not at the top: each process that evaluate starts imports this file, and has no use for it
    from aklr.plugins.check import check

    verdicts = {True: "pass", False: "FAIL", None: "not checked"}
    counts = dict.fromkeys(verdicts.values(), 0)
    for result in check():
        verdict = verdicts[result.passed]
        counts[verdict] += 1
        reason = f": {result.reason}" if result.reason else ""
        line = f"{result.name}  {result.check}  {verdict}{reason}"
        print(line, flush=True)  # noqa: T201 - the command prints each result once it is known
    summary = ", ".join(f"{count} {verdict}" for verdict, count in counts.items())
    print(summary)  # noqa: T201 - the command prints its summary to the terminal
    return 1 if counts["FAIL"] else 0


# ---- aot ----


def _add_aot_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--arch", type=Arch, choices=list(Arch), required=True)
    parser.add_argument(
        "--qualified",
        action="store_true",
        help="only kernels qualified on a workload, on a machine of the arch",
    )
    parser.add_argument(
        "--workers", type=_workers, help="codes compiled at once; by default as CPUs and memory allow"
    )
    parser.add_argument(
        "--kernels",
        type=Path,
        nargs="+",
        help="kernel files or directories; by default every kernel of the arch",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=AOT_DIR,
        help="where the artifacts go; by default where they are loaded from",
    )


def _workers(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is no number of workers, 1 or more")
    return int(text)


def _aot_build(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """1 if a kernel failed to compile, and then the artifacts are left as they were."""
    # not at the top: only this command compiles ahead
    from aklr.core.aot.compile import build_artifacts

    paths = kernel_files(args.kernels, args.arch)
    if not paths:
        parser.error("no kernel file to compile")
    report = build_artifacts(paths, args.arch, args.out, args.qualified, args.workers)
    print(report.text())  # noqa: T201 - the command prints its report to the terminal
    return 1 if report.failed else 0


def _aot_show() -> int:
    from aklr.core.aot.compile import show

    print(show(AOT_DIR))  # noqa: T201 - the command prints what it is asked for to the terminal
    return 0


if __name__ == "__main__":
    sys.exit(main())

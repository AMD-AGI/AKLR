# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's commands:

python -m aklr evaluate: check operators, put kernels through tasks, write their results and reports.
python -m aklr build: compile kernels ahead of time.
"""

import argparse
import sys
from pathlib import Path

import torch

from aklr.core.kernel.aot import build_artifacts
from aklr.core.kernel.build import AOT_DIR
from aklr.core.platform.device import Arch, arch
from aklr.evaluation.report import report, write_results
from aklr.evaluation.runner import (
    check_operators,
    evaluate,
    kernel_files,
    operator_files,
    read_kernel,
    without_kernels_of,
)
from aklr.evaluation.tasks import TASKS, Task


def main() -> int:
    """Runs the command given and returns its exit code."""
    parser = argparse.ArgumentParser(prog="python -m aklr")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = commands.add_parser("evaluate", help="check operators, put kernels through tasks")
    _add_evaluate_arguments(evaluate_parser)
    build_parser = commands.add_parser("build", help="compile kernels ahead of time")
    _add_build_arguments(build_parser)

    args = parser.parse_args()
    if args.command == "evaluate":
        return _evaluate(args, evaluate_parser)
    return _build(args, build_parser)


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
    parser.add_argument(
        "--fail-fast", action="store_true", help="start no other kernel once one has failed a task"
    )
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
    """1 if static_check finds an operator wrong, whose kernels are then not evaluated. Else 0, whatever the
    kernels' results are: they are in the files it writes.
    """
    devices = args.devices or list(range(torch.cuda.device_count()))
    on_gpu = any(task.needs_gpu for task in args.tasks)
    if on_gpu and not devices:
        parser.error("no GPU, which these tasks need")
    paths = kernel_files(args.kernels, arch(devices[0]) if on_gpu else None)
    operators = operator_files(args.kernels) if TASKS["static_check"] in args.tasks else []
    if not paths and not operators:
        parser.error("no operator.py and no kernel file to evaluate")
    wrong = check_operators(operators)
    paths = without_kernels_of(paths, wrong)
    for results in evaluate(paths, args.tasks, devices, args.seed, args.repeats) if paths else ():
        write_results(results, args.out)
        print(report(results))  # noqa: T201 - the command prints its report to the terminal
        if args.fail_fast and any(task.passed is False for of in results.results for task in of.tasks):
            break  # those being evaluated at the same time run to their end, and are not written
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


# ---- build ----


def _add_build_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--arch", type=Arch, choices=list(Arch), required=True)
    parser.add_argument("--workers", type=int, default=8, help="codes compiled at once")
    parser.add_argument(
        "--kernels",
        type=Path,
        nargs="+",
        help="kernel files or directories; by default every kernel of the arch",
    )
    parser.add_argument(
        "--disable-jit", action="store_true", help="raise where a kernel cannot be compiled ahead"
    )


def _build(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    """Raises where a kernel fails to compile, and then the arch's artifacts are as they were."""
    paths = kernel_files(args.kernels, args.arch)
    if not paths:
        parser.error("no kernel file to compile")
    kernels = [read_kernel(path) for path in paths]
    count = build_artifacts(kernels, args.arch, AOT_DIR, args.workers, args.disable_jit)
    print(f"{count} codes compiled into {AOT_DIR / args.arch}")  # noqa: T201 - what the command did
    return 0


if __name__ == "__main__":
    sys.exit(main())

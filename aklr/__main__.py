# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""AKLR's commands:

python -m aklr evaluate: put kernels through tasks, write their results and reports, print the reports.
python -m aklr check: check that the plugins keep to their contracts, whether or not they have kernels. With
--gpu also inside the engines installed.
"""

import argparse
import sys
from pathlib import Path

import torch

from aklr.core.platform.device import arch
from aklr.evaluation.report import report, write_results
from aklr.evaluation.runner import evaluate, kernel_files
from aklr.evaluation.tasks import TASKS, Task


def main() -> int:
    """Runs the command given and returns its exit code."""
    parser = argparse.ArgumentParser(prog="python -m aklr")
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = commands.add_parser("evaluate", help="put kernels through tasks, write their results")
    _add_evaluate_arguments(evaluate_parser)
    check_parser = commands.add_parser("check", help="check that the plugins keep to their contracts")
    check_parser.add_argument(
        "--gpu", action="store_true", help="also run the engines installed, with AKLR's plugins in place"
    )

    args = parser.parse_args()
    if args.command == "evaluate":
        return _evaluate(args, evaluate_parser)
    if args.gpu and not torch.cuda.is_available():
        check_parser.error("no GPU, which --gpu needs")
    return _check(gpu=args.gpu)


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


def _check(*, gpu: bool) -> int:
    """1 if a check failed. One that cannot be made on this machine is no failure."""
    # not at the top: each process that evaluate starts imports this file, and has no use for it
    from aklr.plugins.check import check

    verdicts = {True: "pass", False: "FAIL", None: "not checked"}
    counts = dict.fromkeys(verdicts.values(), 0)
    for result in check(gpu=gpu):
        verdict = verdicts[result.passed]
        counts[verdict] += 1
        reason = f": {result.reason}" if result.reason else ""
        line = f"{result.name}  {result.check}  {verdict}{reason}"
        print(line, flush=True)  # noqa: T201 - the command prints each result once it is known
    summary = ", ".join(f"{count} {verdict}" for verdict, count in counts.items())
    print(summary)  # noqa: T201 - the command prints its summary to the terminal
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())

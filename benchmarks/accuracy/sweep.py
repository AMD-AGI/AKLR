# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Evaluate one planned group in its verified Docker image."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from utils.files import read_json

from accuracy.model_config import niah_fits


def summarize(out: Path, exit_code: int) -> int:
    """Write each phase's evaluation counts to the job summary."""
    try:
        results = read_json(out / "results.json")
        rows, ok_total, expected_total = [], 0, 0
        for name, phase in results["phases"].items():
            found = [item for run in phase["runs"] for item in [run["gsm8k"], *run["niah"].values()] if item]
            found = [item for item in found if item["status"] != "n/a"]
            ok = sum(item["status"] == "ok" for item in found)
            failed = len(found) - ok
            per_repeat = 1 + sum(
                niah_fits(length, results["run"]["max_model_len"])
                for length in results["run"]["suites"]["niah"]["lengths"]
            )
            expected = per_repeat * phase["repeats"]
            ok_total, expected_total = ok_total + ok, expected_total + expected
            rows.append(
                f"| {name} | AKLR {phase['mode']} | {ok} | {failed} | {max(0, expected - ok - failed)} |"
            )
        status = "Success" if ok_total == expected_total and not exit_code else "Partial success"
        if exit_code or not ok_total:
            status, exit_code = "Failed", exit_code or 1
        lines = [
            f"## AKLR accuracy sweep: {status}",
            "",
            "| Phase | Mode | OK | Failed | Not completed |",
            "| --- | --- | ---: | ---: | ---: |",
            *rows,
        ]
        if results["run"].get("error"):
            lines += ["", f"Error: {results['run']['error']}"]
    except (OSError, ValueError, KeyError, TypeError):
        exit_code = exit_code or 1
        lines = ["## AKLR accuracy sweep: Failed", "", "No usable results were saved."]
    summary = "\n".join(lines) + "\n"
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
            output.write(summary)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m accuracy sweep", description=__doc__)
    parser.add_argument("--plan", type=Path, help="plan.json of one group; required unless --summarize")
    parser.add_argument("--hub", type=Path, help="host HF hub cache; required unless --in-container")
    parser.add_argument("--in-container", action="store_true", help="evaluate inside the prepared container")
    parser.add_argument(
        "--summarize",
        type=int,
        metavar="EXIT_CODE",
        help="only summarize the results in --out, evaluated elsewhere (on SaFE) with this exit code",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, help="host kernel cache; defaults to <out>/cache")
    parser.add_argument(
        "--work", type=Path, help="host work directory (lm-eval, datasets); defaults to <out>/work"
    )
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    if args.summarize is not None:
        return summarize(args.out, args.summarize)
    if args.plan is None:
        parser.error("--plan is required")
    options = ["--run-id", args.run_id] if args.run_id is not None else []
    if args.in_container:
        if args.hub is not None or args.cache is not None:
            parser.error("--hub and --cache configure Docker and cannot be used with --in-container")
        from accuracy import runtime

        work = args.work or args.out / "work"
        return runtime.main([*options, "--plan", str(args.plan), "--out", str(args.out), "--work", str(work)])
    from accuracy import launcher

    return summarize(args.out, launcher.run(args, options))

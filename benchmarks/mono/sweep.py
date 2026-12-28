# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Measure one planned group here, in the framework's image with AKLR installed (a SaFE pod), or summarize the
results such a measurement saved."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from utils.files import read_json

from mono import runtime
from mono.config import JOB_REASONS, MODES, SWEEP_ERROR


def job_reason(reports: Path | None) -> str | None:
    """Why the SaFE job failed outside its tests, as safe_gpu_job.py left it in its reports, or None."""
    for name in JOB_REASONS if reports else ():
        try:
            return (reports / name).read_text().strip() or None
        except OSError:
            continue
    return None


def summarize(out: Path, exit_code: int, reports: Path | None = None) -> int:
    """Write each side's measurement to the job summary; without results, why the job saved none, also beside
    where they would be, for the report."""
    try:
        results = read_json(out / "results.json")
        rows, ok = [], 0
        for side, record in results["sides"].items():
            point = record.get("point") or {}
            status = point.get("status", "not measured")
            ok += status == "ok"
            error = (point.get("error") or "").replace("|", "/")[:200]
            rows.append(f"| {side} | {MODES[side]} | {status} | {error} |")
        status = "Success" if ok == len(rows) and not exit_code else "Partial success"
        if exit_code or not ok:
            status, exit_code = "Failed", exit_code or 1
        lines = [
            f"## Mono kernel sweep: {status}",
            "",
            "| Side | AKLR | Status | Error |",
            "| --- | --- | --- | --- |",
            *rows,
        ]
        if results["run"].get("error"):
            lines += ["", f"Error: {results['run']['error']}"]
    except (OSError, ValueError, KeyError, TypeError):
        exit_code = exit_code or 1
        lines = ["## Mono kernel sweep: Failed", "", "No usable results were saved."]
        if reason := job_reason(reports):
            lines.append(f"Error: {reason}")
            out.mkdir(parents=True, exist_ok=True)
            (out / SWEEP_ERROR).write_text(f"{reason}\n")
    summary = "\n".join(lines) + "\n"
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
            output.write(summary)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -m mono sweep", description=__doc__)
    parser.add_argument("--plan", type=Path, help="plan.json of one group; required unless --summarize")
    parser.add_argument(
        "--summarize",
        type=int,
        metavar="EXIT_CODE",
        help="only summarize the results in --out, measured elsewhere (on SaFE) with this exit code",
    )
    parser.add_argument("--reports", type=Path, help="with --summarize: the SaFE job's reports (gpu-reports)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--work", type=Path, help="work directory; defaults to <out>/work")
    parser.add_argument("--run-id")
    args = parser.parse_args(argv)
    if args.summarize is not None:
        return summarize(args.out, args.summarize, args.reports)
    if args.plan is None:
        parser.error("--plan is required")
    options = ["--run-id", args.run_id] if args.run_id is not None else []
    work = args.work or args.out / "work"
    return runtime.main([*options, "--plan", str(args.plan), "--out", str(args.out), "--work", str(work)])

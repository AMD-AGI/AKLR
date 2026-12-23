#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One short Kineto window on a rollout engine of a Miles run in flight: which GPU kernels the engine ran, how often,
and what share of its GPU time each took (the dashboard's table B).

    kineto_window.py --log <run>.log --trace-dir <node-local dir> --summary-out kineto_window.json --stop-file <file>

It watches the run's log and opens the window in a steady step: after train step AFTER_STEP, in one whose trainer
waited for its batch. It runs beside a short traced run made for it (run_track_b.py's evidence run), never beside a
timed arm: a profiled engine is slower. The summary's `status` is CAPTURED, or says why there is no table: NO_ENGINE,
NO_STEADY_STEP, START_FAILED, NO_TRACE, NO_GPU_KERNELS.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.profilers.analyze_traces import classify_kernel, gpu_kernels
from rl_e2e.runners.freeze_gc_watch import call, engines_of

STEP_END = re.compile(r"perf\.py:\d+ - perf (\d+): \{")
BATCH_READY = re.compile(
    r"rollout_executor\] metrics\.py:\d+ - perf (\d+): \{[^\n]*?'perf/rollout_time': ([-+\d.eE]+)"
)
AFTER_STEP = 2
WAITED_S = 1.0  # as gates/g3_verdict.py tells a step that waited from one that trained on a backlog
ENGINE_STEPS = 128  # scheduler steps the engine profiles
KERNELS_LISTED = 60
TIMEOUT_S = 5400.0
TRACE_TIMEOUT_S = 600.0
POLL_S = 2.0
CAPTURED = "CAPTURED"


def steps_ended(text: str) -> list[int]:
    return sorted({int(step) for step in STEP_END.findall(text)})


def waited_steps(text: str) -> list[int]:
    """The train steps whose trainer waited for its batch: the engines, not a backlog, decide when one starts."""
    return sorted({int(step) for step, wait in BATCH_READY.findall(text) if float(wait) > WAITED_S})


def steady_now(text: str) -> bool:
    """A step after AFTER_STEP that waited is under way: its batch has just arrived, the engines work on the next."""
    ended, waited = steps_ended(text), waited_steps(text)
    return bool(ended and waited and ended[-1] >= AFTER_STEP and waited[-1] > max(ended[-1], AFTER_STEP))


def kernel_table(traces: list[Path]) -> dict:
    """The traces' GPU kernels by symbol and by category: calls, GPU time, share of all kernels' time."""
    kernels: dict[str, dict] = {}
    categories: dict[str, dict] = {}
    total_us = span_us = 0.0
    for trace in traces:
        found, span = gpu_kernels(trace)
        span_us = max(span_us, span)
        for symbol, (calls, spent) in found.items():
            category = classify_kernel(symbol)
            total_us += spent
            for entry in (kernels.setdefault(symbol, {"symbol": symbol, "category": category, "calls": 0, "us": 0.0}),
                          categories.setdefault(category, {"category": category, "calls": 0, "us": 0.0})):  # fmt: skip
                entry["calls"] += calls
                entry["us"] += spent

    def ranked(entries) -> list[dict]:
        rows = []
        for entry in sorted(entries, key=lambda e: -e["us"]):
            spent = entry.pop("us")
            rows.append({**entry, "gpu_ms": round(spent / 1000, 3), "avg_us": round(spent / entry["calls"], 2),
                         "share_pct": round(100 * spent / total_us, 2)})  # fmt: skip
        return rows

    listed = ranked(kernels.values())
    return {
        "gpu_kernel_events": sum(k["calls"] for k in listed),
        "distinct_symbols": len(listed),
        "gpu_kernel_ms": round(total_us / 1000, 3),
        "window_span_ms": round(span_us / 1000, 2),
        # above 100% where kernels overlap
        "gpu_busy_pct_of_span": round(100 * total_us / span_us, 1) if span_us else None,
        "categories": ranked(categories.values()),
        "kernels": listed[:KERNELS_LISTED],
        "kernels_listed": len(listed[:KERNELS_LISTED]),
        "share_pct_listed": round(sum(k["share_pct"] for k in listed[:KERNELS_LISTED]), 2),
    }


def new_traces(directory: Path, before: set[Path]) -> list[Path]:
    """The traces the engine wrote since, each whole: a file is once its size has stopped changing."""
    sizes: dict[Path, int] = {}
    deadline = time.time() + TRACE_TIMEOUT_S
    while time.time() < deadline:
        time.sleep(POLL_S)
        now = {path: path.stat().st_size for path in directory.glob("*.json*") if path not in before}
        if now and now == sizes and all(now.values()):
            return sorted(now)
        sizes = now
    return []


def capture(args: argparse.Namespace) -> dict:
    deadline = time.time() + TIMEOUT_S
    while True:
        text = args.log.read_text(errors="replace") if args.log.is_file() else ""
        if engines_of(text) and steady_now(text):
            break
        if args.stop_file.exists() or time.time() > deadline:
            found = {"steps_ended": steps_ended(text), "steps_that_waited": waited_steps(text)}
            if not engines_of(text):
                return {"status": "NO_ENGINE", **found}
            return {"status": "NO_STEADY_STEP", **found, "error": f"no step after {AFTER_STEP} waited more than {WAITED_S} s "
                    "for its batch before the run ended"}  # fmt: skip
        time.sleep(POLL_S)

    host, port = engines_of(text)[0]
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    before = set(args.trace_dir.iterdir())
    window = {"window_in_step": waited_steps(text)[-1], "num_steps": ENGINE_STEPS}
    status, reply = call(f"http://{host}:{port}/start_profile", {
        "output_dir": str(args.trace_dir), "num_steps": ENGINE_STEPS, "activities": ["CPU", "GPU"],
        "record_shapes": False, "with_stack": False, "profile_prefix": "track_b_kineto"})  # fmt: skip
    if status != 200:
        return {"status": "START_FAILED", **window, "error": reply}
    traces = new_traces(args.trace_dir, before)
    if not traces:
        call(f"http://{host}:{port}/stop_profile", {})  # leave no profiler open in the engine
        return {"status": "NO_TRACE", **window, "error": f"no trace after {TRACE_TIMEOUT_S:.0f} s"}
    table = kernel_table(traces)
    return {"status": CAPTURED if table["gpu_kernel_events"] else "NO_GPU_KERNELS", **window, **table,
            "trace_mb": round(sum(path.stat().st_size for path in traces) / 2**20, 2)}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", type=Path, required=True, help="the Miles run's log, as it is being written")
    parser.add_argument("--trace-dir", type=Path, required=True, help="where the engine writes the trace")
    parser.add_argument("--summary-out", type=Path, required=True)
    parser.add_argument(
        "--stop-file", type=Path, required=True, help="give up when it appears (the run ended)"
    )
    args = parser.parse_args(argv)
    summary = capture(args)
    args.summary_out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[kineto_window] {summary['status']} {summary.get('error', '')}", flush=True)
    return 0 if summary["status"] == CAPTURED else 1


if __name__ == "__main__":
    sys.exit(main())

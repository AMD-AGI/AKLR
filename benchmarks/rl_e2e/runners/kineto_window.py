#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One short Kineto window on a rollout engine of a Miles run in flight: which GPU kernels the engine really ran,
how often, and what share of its GPU time each took (the dashboard's table B).

AKLR's own trace (`AKLR_TRACE`, table A) says which distinct calls the dispatch served or fell back from, once
each. It does not say how often a kernel ran or what it cost. This watcher reads the run's log, and once train
step --after-step has ended (the engines are past their start, a weight update has reached them, and the trainer
is in a steady step) it asks one engine for a profile of --num-steps scheduler steps (`POST /start_profile`,
SGLang's own profiler; the engine stops it itself after that many steps), waits for the trace, and sums its GPU
kernel events by symbol.

    kineto_window.py --log <run>.log --after-step 2 --trace-dir <node-local dir> --summary-out kineto_window.json

It runs beside a short traced run made for it (rl_e2e/run_track_b.py's evidence run), never beside a timed arm: a
profiled engine is slower while the window is open. The summary's `status` is CAPTURED, or says why not
(NO_ENGINE, STEP_NOT_REACHED, NO_STEADY_STEP, START_FAILED, NO_TRACE, NO_GPU_KERNELS): a table that could not be made is named,
not left empty. Standard library only (profilers/analyze_traces.py reads the trace).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from rl_e2e.profilers.analyze_traces import parse_single_trace

LAUNCH = re.compile(r"sglang\.launch_server\b.*?--host[ =']+([\w.\-]+).*?--port[ =']+(\d+)")
LAUNCH_PORT_FIRST = re.compile(r"sglang\.launch_server\b.*?--port[ =']+(\d+).*?--host[ =']+([\w.\-]+)")
STEP_END = re.compile(r"perf\.py:\d+ - perf (\d+): \{")
BATCH_READY = re.compile(
    r"rollout_executor\] metrics\.py:\d+ - perf (\d+): \{[^\n]*?'perf/rollout_time': ([-+\d.eE]+)"
)
CAPTURED = "CAPTURED"


def engines_of(text: str) -> list[tuple[str, int]]:
    """The rollout engines' (host, port), in the order Miles launched them."""
    found: list[tuple[str, int]] = []
    for line in text.splitlines():
        if "launch_server" not in line:
            continue
        match = LAUNCH.search(line)
        pair = (match.group(1), int(match.group(2))) if match else None
        if pair is None:
            match = LAUNCH_PORT_FIRST.search(line)
            pair = (match.group(2), int(match.group(1))) if match else None
        if pair and pair not in found:
            found.append(pair)
    return found


def steps_ended(text: str) -> list[int]:
    return sorted({int(step) for step in STEP_END.findall(text)})


def waited_steps(text: str, threshold_s: float) -> list[int]:
    """The train steps whose batch the trainer waited for (the rollout side's record of the exposed wait): the
    engines, not a backlog, decide when such a step starts."""
    return sorted({int(step) for step, wait in BATCH_READY.findall(text) if float(wait) > threshold_s})


def post(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, str]:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})  # fmt: skip
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode(errors="replace")[:300]
    except Exception as error:  # reported in the summary, not raised
        return -1, repr(error)[:300]


def traces_in(directory: Path) -> list[Path]:
    return sorted([*directory.glob("*.json.gz"), *directory.glob("*.json")])


def kernel_table(traces: list[Path], top: int) -> dict:
    """The GPU kernels of the window's traces by symbol: calls, GPU time, share of the window's GPU kernel time."""
    kernels: dict[str, dict] = {}
    total_ms = span_ms = 0.0
    count = 0
    for trace in traces:
        summary, rows = parse_single_trace(trace)
        total_ms += summary["total_gpu_kernel_ms"]
        span_ms = max(span_ms, summary["wall_span_ms"])
        count += summary["num_gpu_kernels"]
        for row in rows:
            entry = kernels.setdefault(
                row["name"], {"symbol": row["name"], "category": row["category"], "calls": 0, "gpu_ms": 0.0}
            )
            entry["calls"] += row["count"]
            entry["gpu_ms"] += row["total_ms"]
    ranked = sorted(kernels.values(), key=lambda k: k["gpu_ms"], reverse=True)
    for entry in ranked:
        entry["gpu_ms"] = round(entry["gpu_ms"], 3)
        entry["avg_us"] = round(1000.0 * entry["gpu_ms"] / max(entry["calls"], 1), 2)
        entry["share_pct"] = round(100.0 * entry["gpu_ms"] / total_ms, 2) if total_ms > 0 else None
    categories: dict[str, dict] = {}
    for entry in ranked:
        cat = categories.setdefault(
            entry["category"], {"category": entry["category"], "calls": 0, "gpu_ms": 0.0}
        )
        cat["calls"] += entry["calls"]
        cat["gpu_ms"] += entry["gpu_ms"]
    by_category = sorted(categories.values(), key=lambda c: c["gpu_ms"], reverse=True)
    for cat in by_category:
        cat["gpu_ms"] = round(cat["gpu_ms"], 3)
        cat["share_pct"] = round(100.0 * cat["gpu_ms"] / total_ms, 2) if total_ms > 0 else None
    return {
        "gpu_kernel_events": count,
        "distinct_symbols": len(ranked),
        "gpu_kernel_ms": round(total_ms, 3),
        "window_span_ms": round(span_ms, 2),
        # the kernels' time over the window's span: above 100% where kernels overlap, below it where the GPU idles
        "gpu_busy_pct_of_span": round(100.0 * total_ms / span_ms, 1) if span_ms > 0 else None,
        "categories": by_category,
        "kernels": ranked[:top],
        "kernels_listed": min(top, len(ranked)),
        "share_pct_listed": round(sum(k["share_pct"] or 0.0 for k in ranked[:top]), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", required=True, help="the Miles run's log, as it is being written")
    parser.add_argument(
        "--after-step", type=int, default=2, help="open the window once this train step has ended"
    )
    parser.add_argument("--steady-rollout-s", type=float, default=None,
                        help="and only in a step whose trainer waited longer than this for its batch (a steady, "
                        "rollout-bound step; 1.0 as G3 tells a backlog step from one that waited). Without it the "
                        "window opens right after --after-step, steady or not")  # fmt: skip
    parser.add_argument(
        "--engine-index", type=int, default=0, help="which of the run's engines, in launch order"
    )
    parser.add_argument("--num-steps", type=int, default=128, help="scheduler steps the engine profiles")
    parser.add_argument(
        "--trace-dir", required=True, help="where the engine writes the trace: a node-local directory"
    )
    parser.add_argument("--summary-out", required=True)
    parser.add_argument("--top", type=int, default=60, help="kernels listed, by GPU time")
    parser.add_argument("--timeout", type=float, default=3600.0, help="seconds to wait for --after-step")
    parser.add_argument(
        "--trace-timeout", type=float, default=600.0, help="seconds to wait for the trace after the start"
    )
    parser.add_argument("--poll-s", type=float, default=2.0)
    parser.add_argument("--stop-file", help="give up when this file appears (the run ended)")
    args = parser.parse_args(argv)

    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"tool": "kineto_window", "log": Path(args.log).name, "after_step": args.after_step,
                     "num_steps": args.num_steps, "engine_index": args.engine_index, "status": "STEP_NOT_REACHED"}  # fmt: skip

    def finish(status: str, **more) -> int:
        summary.update(status=status, **more)
        out = Path(args.summary_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
        print(f"[kineto_window] {status} " + json.dumps({k: summary.get(k) for k in ("engine", "steps_ended_at_start",
              "gpu_kernel_events", "distinct_symbols", "window_span_ms", "error")}), flush=True)  # fmt: skip
        return 0 if status == CAPTURED else 1

    deadline = time.time() + args.timeout
    text, engines, ended = "", [], []
    while time.time() < deadline:
        try:
            text = Path(args.log).read_text(errors="replace")
        except OSError:
            text = ""
        engines, ended = engines_of(text), steps_ended(text)
        waited = (
            []
            if args.steady_rollout_s is None
            else [n for n in waited_steps(text, args.steady_rollout_s) if n > args.after_step]
        )
        # a step that waited and has not ended yet: its batch has just arrived, the engines are working on the next
        steady_now = args.steady_rollout_s is None or bool(waited and (not ended or waited[-1] > ended[-1]))
        if ended and ended[-1] >= args.after_step and len(engines) > args.engine_index and steady_now:
            break
        if args.stop_file and Path(args.stop_file).exists():
            break
        time.sleep(args.poll_s)
    if len(engines) <= args.engine_index:
        return finish("NO_ENGINE", engines_seen=len(engines), steps_ended=ended)
    if not ended or ended[-1] < args.after_step:
        return finish("STEP_NOT_REACHED", steps_ended=ended)
    if not steady_now:
        return finish(
            "NO_STEADY_STEP",
            steps_ended=ended,
            steps_that_waited=waited_steps(text, args.steady_rollout_s),
            error=f"no step after {args.after_step} waited more than {args.steady_rollout_s} s for its batch before the run ended",
        )

    host, port = engines[args.engine_index]
    summary.update(
        engine=f"{host}:{port}",
        engines_seen=len(engines),
        steps_ended_at_start=ended,
        steady_rollout_s=args.steady_rollout_s,
        steps_that_waited=waited,
    )
    before = set(traces_in(trace_dir))
    started = time.time()
    request = {
        "output_dir": str(trace_dir),
        "num_steps": args.num_steps,
        "activities": ["CPU", "GPU"],
        "record_shapes": False,
        "with_stack": False,
        "profile_prefix": "track_b_kineto",
    }
    status, body = post(f"http://{host}:{port}/start_profile", request)
    for _again in range(3):  # an engine that does not answer yet (a connection refused) is asked again
        if status != -1:
            break
        time.sleep(5 * args.poll_s)
        status, body = post(f"http://{host}:{port}/start_profile", request)
    summary.update(start_profile_status=status, start_profile_reply=body,
                   started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)))  # fmt: skip
    if status != 200:
        return finish("START_FAILED", error=body)

    # the engine writes the trace when its window closes; a file is whole once its size has stopped changing
    new, sizes = [], {}
    stop = started + args.trace_timeout
    while time.time() < stop:
        time.sleep(args.poll_s)
        new = [p for p in traces_in(trace_dir) if p not in before]
        now = {p: p.stat().st_size for p in new}
        if new and now == sizes and all(size > 0 for size in now.values()):
            break
        sizes = now
    if not new:
        post(f"http://{host}:{port}/stop_profile", {}, 60)  # leave no profiler open in the engine
        return finish("NO_TRACE", error=f"no trace in {trace_dir} after {args.trace_timeout:.0f} s")
    try:
        ended_after = steps_ended(Path(args.log).read_text(errors="replace"))
    except OSError:
        ended_after = ended
    summary.update(trace_files=[p.name for p in new], trace_mb=round(sum(p.stat().st_size for p in new) / 2**20, 2),
                   trace_ready_after_s=round(time.time() - started, 1), steps_ended_at_end=ended_after,
                   # the train step under way when the window opened
                   window_in_step=ended[-1] + 1)  # fmt: skip
    try:
        table = kernel_table(new, args.top)
    except Exception as error:
        return finish(
            "NO_GPU_KERNELS", error=f"the trace did not parse: {type(error).__name__}: {error}"[:400]
        )
    summary.update(table)
    if not table["gpu_kernel_events"]:
        return finish("NO_GPU_KERNELS", error="the trace holds no GPU kernel event")
    return finish(CAPTURED)


if __name__ == "__main__":
    sys.exit(main())

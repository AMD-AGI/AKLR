# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The driver the kernel_agents loop calls, in front of the AKLR task's ``driver.py``.

The loop calls ``python driver_adapter.py --shape S [--mode M]`` for correctness and adds ``--bench-mode`` for a
benchmark, and reads ``allclose:`` and ``median_ms:``. Correctness runs go to the AKLR driver as they are. A benchmark
scores the kernel as AKLR does, the mean over the workloads of the anchor's time over the kernel's, and reports it as
``median_ms = sum(anchor) / score``; with ``AKLR_FORGE_PAIRS`` set, the candidate is timed in pairs beside the kernel
kept so far, and the number reported is the incumbent's ``median_ms`` scaled by the two scores of those pairs.

Environment, set by ``kernelforge.utils.loop``: ``AKLR_FORGE_DRIVER`` (the AKLR driver), ``AKLR_FORGE_STATE`` (the folder of
``anchor.json``, ``bench.jsonl`` and the incumbent's checkouts), ``AKLR_FORGE_PAIRS``, ``AKLR_FORGE_TIMEOUT`` (seconds
of one driver run), ``AKLR_FORGE_INCUMBENT`` and ``AKLR_FORGE_INCUMBENT_MS`` (the kept commit and its ``median_ms``),
and ``AKLR_FORGE_PROFILE_RUN`` (a profiler is attached: run the kernel once, untimed).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kernelforge.utils.timing import (  # noqa: E402
    TimingError,
    checkout_tree,
    git,
    load_anchor,
    mean_case_speedup,
    run_driver,
    time_once,
    time_pairs,
    tree_of,
)


def _parse(argv: list[str]) -> argparse.Namespace:
    """The loop's arguments. Its speed stage passes ``--bench-mode candidate`` and then a bare ``--bench-mode``; the
    named mode is the one meant."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--shape", default="")
    parser.add_argument("--mode", default="")
    parser.add_argument("--bench-mode", nargs="?", const="current", default=None, action="append")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    args, _ = parser.parse_known_args(argv)
    modes = args.bench_mode or []
    args.bench_mode = next((mode for mode in modes if mode != "current"), modes[0] if modes else None)
    return args


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name) or default)
    except ValueError:
        return default


def _correctness(driver: Path, timeout: float) -> int:
    completed = run_driver(driver, [], timeout=timeout)
    sys.stdout.write(completed.stdout)
    sys.stderr.write(completed.stderr)
    if completed.timed_out:
        print(f"kernelforge: the driver ran past {timeout:.0f}s", file=sys.stderr)
    return completed.returncode or (1 if completed.timed_out else 0)


def _anchor(state: Path, case_times: dict[str, float]) -> dict[str, float]:
    """The anchor's per-workload times; without one, the kernel measured first becomes it."""
    path = state / "anchor.json"
    if not path.is_file():
        state.mkdir(parents=True, exist_ok=True)
        payload = {
            "wall_ms": sum(case_times.values()),
            "case_times": case_times,
            "label": "the starting kernel",
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return load_anchor(path)[1]


def _bench(driver: Path, state: Path, args: argparse.Namespace, timeout: float) -> int:
    workspace = driver.parent
    pairs = int(_env_float("AKLR_FORGE_PAIRS", 0))
    incumbent = os.environ.get("AKLR_FORGE_INCUMBENT", "")
    incumbent_ms = _env_float("AKLR_FORGE_INCUMBENT_MS", 0.0)
    head = git(workspace, "rev-parse", "HEAD")
    if args.bench_mode == "candidate":
        print("kernelforge: the speed stage is decided by the paired benchmark, not here")
        return 0
    record: dict = {"time": time.time(), "head": head, "tree": tree_of(workspace, head)}
    try:
        if args.bench_mode == "incumbent" and incumbent:
            target = checkout_tree(workspace, incumbent, state / "trees") / driver.name
            cases = time_once(target, warmup=args.warmup, iters=args.iters, timeout=timeout)
            record["timed"] = incumbent
        elif pairs > 0 and incumbent and incumbent_ms > 0 and tree_of(workspace, incumbent) != record["tree"]:
            other = checkout_tree(workspace, incumbent, state / "trees") / driver.name
            deadline = time.monotonic() + timeout * 2 * pairs
            cases, kept = time_pairs(
                driver,
                other,
                pairs=pairs,
                warmup=args.warmup,
                iters=args.iters,
                deadline=deadline,
                timeout=timeout,
            )
            anchor = _anchor(state, cases)
            record["incumbent"] = incumbent
            record["incumbent_speedup"] = mean_case_speedup(anchor, kept)
            record["incumbent_case_ms"] = kept
        else:
            cases = time_once(driver, warmup=args.warmup, iters=args.iters, timeout=timeout)
        anchor = _anchor(state, cases)
        speedup = mean_case_speedup(anchor, cases)
    except (TimingError, ValueError) as error:
        print(f"kernelforge: {error}", file=sys.stderr)
        return 1
    if "incumbent_speedup" in record:
        reported = incumbent_ms * record["incumbent_speedup"] / speedup
    else:
        reported = sum(anchor.values()) / speedup
    record |= {"case_ms": cases, "speedup": speedup, "reported_ms": reported, "pairs": pairs}
    with (state / "bench.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    for case_id, milliseconds in sorted(cases.items()):
        print(f"case_ms: {case_id} {milliseconds:.6f}")
    if "incumbent_speedup" in record:
        print(f"incumbent_mean_case_speedup: {record['incumbent_speedup']:.6f}")
    print(f"mean_case_speedup: {speedup:.6f}")
    print(f"median_ms: {reported:.6f}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    driver = Path(os.environ["AKLR_FORGE_DRIVER"]).resolve()
    if os.environ.get("AKLR_FORGE_PROFILE_RUN") == "1":
        os.execv(sys.executable, [sys.executable, str(driver), "--profile-run"])
    state = Path(os.environ["AKLR_FORGE_STATE"]).resolve()
    timeout = _env_float("AKLR_FORGE_TIMEOUT", 900.0)
    args = _parse(argv)
    if args.bench_mode is None:
        return _correctness(driver, timeout)
    return _bench(driver, state, args, timeout)


if __name__ == "__main__":
    sys.exit(main())

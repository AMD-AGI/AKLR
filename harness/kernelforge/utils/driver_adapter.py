# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The driver the kernel_agents loop calls, in front of the AKLR task's ``driver.py``.

The loop calls ``python driver_adapter.py --shape S [--mode M]`` for correctness and adds ``--bench-mode`` for a
benchmark, and reads ``allclose:`` and ``median_ms:``. Correctness runs go to the AKLR driver as they are. A benchmark
scores the kernel as AKLR does, the mean over the workloads of the anchor's time over the kernel's, and reports it as
``median_ms = sum(anchor) / score``. With ``AKLR_FORGE_PAIRS`` set, the candidate is timed in pairs beside the kernel
kept so far and judged by them (``timing.paired_keep``, against the noise ``noise_floor.json`` holds): a candidate
kept reports the kept kernel's ``median_ms`` over the pairs' mean score, any other no less than that ``median_ms``;
when the loop has no time for the kept kernel (the start's benchmark failed), a candidate not kept reports none.

Environment, set by ``kernelforge.utils.loop``: ``AKLR_FORGE_DRIVER`` (the AKLR driver), ``AKLR_FORGE_STATE`` (the folder of
``anchor.json``, ``bench.jsonl`` and the incumbent's checkouts), ``AKLR_FORGE_PAIRS``, ``AKLR_FORGE_TIMEOUT`` (seconds
of one driver run), ``AKLR_FORGE_INCUMBENT`` and ``AKLR_FORGE_INCUMBENT_MS`` (the kept commit and its ``median_ms``),
and ``AKLR_FORGE_PROFILE_RUN`` (a profiler is attached: run the kernel once, untimed).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from kernelforge.utils.timing import (  # noqa: E402
    MAX_PAIRS,
    NULL_PAIRS,
    PAIR_METHOD,
    TimingError,
    checkout_tree,
    git,
    load_anchor,
    mean_case_speedup,
    null_floor,
    paired_keep,
    run_driver,
    time_driver,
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


def _noise_floor(state: Path, kept: Path, run: dict) -> float:
    """The campaign's noise floor: measured once, on the first kernel kept that a candidate is paired with."""
    path = state / "noise_floor.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("method") == PAIR_METHOD:
            return saved["floor"]
    floor = null_floor(kept, **run)
    payload = {"method": PAIR_METHOD, "floor": floor, "time": time.time()}
    path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    print(f"kernelforge: the noise floor, the kept kernel beside itself: {floor:.4%}")
    return floor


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
            cases = time_driver(target, warmup=args.warmup, iters=args.iters, timeout=timeout)
            record["timed"] = incumbent
        elif pairs > 0 and incumbent and tree_of(workspace, incumbent) != record["tree"]:
            other = checkout_tree(workspace, incumbent, state / "trees") / driver.name
            run = {
                "warmup": args.warmup,
                "iters": args.iters,
                "deadline": time.monotonic() + timeout * 2 * (NULL_PAIRS + MAX_PAIRS),
                "timeout": timeout,
                "rng": random.Random(f"{record['tree']}:{incumbent}"),
            }
            # A failed baseline leaves no anchor. Recover it from the incumbent before judging any pair.
            if not (state / "anchor.json").is_file():
                run["deadline"] += timeout
                _anchor(
                    state,
                    time_driver(
                        other, warmup=args.warmup, iters=args.iters, timeout=timeout, deadline=run["deadline"]
                    ),
                )
            run["anchor"] = load_anchor(state / "anchor.json")[1]
            record["method"] = PAIR_METHOD
            verdict = paired_keep(driver, other, pairs=pairs, floor=_noise_floor(state, other, run), **run)
            cases = verdict.pop("candidate")
            record |= {"incumbent": incumbent, "incumbent_case_ms": verdict.pop("incumbent"), **verdict}
        else:
            cases = time_driver(driver, warmup=args.warmup, iters=args.iters, timeout=timeout)
        anchor = _anchor(state, cases)
        speedup = mean_case_speedup(anchor, cases)
    except (TimingError, ValueError) as error:
        print(f"kernelforge: {error}", file=sys.stderr)
        why, _, tail = str(error).partition("\n")
        findings = [line.strip() for line in tail.splitlines() if line.strip().startswith("aklr_findings:")]
        compact = " ".join(tail.split())
        if findings:
            selected = " ".join(dict.fromkeys(findings))[:150]
            # The round record keeps a reason's last 300 characters: keep which arm failed and the driver's findings.
            record["error"] = why[:120] + " | " + selected
        else:
            # Short enough that a round's record keeps which arm and why.
            record["error"] = why[:160] + (" | " + compact[-110:] if compact else "")
        state.mkdir(parents=True, exist_ok=True)
        with (state / "bench.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        return 1
    reported = None
    if "kept" in record:
        # The engine keeps a time under the kept kernel's: only a candidate the pairs kept reports one. With no time for
        # the kept kernel (the start's benchmark failed) the engine keeps any time, so a candidate not kept reports none.
        mean = statistics.fmean(record["scores"])
        if incumbent_ms > 0:
            reported = incumbent_ms / (mean if record["kept"] else min(mean, 1.0))
        elif record["kept"]:
            reported = sum(record["incumbent_case_ms"].values()) / mean
        record["paired"] = (
            f"{len(record['scores'])} pairs beside the kept kernel, mean {mean:.4f}x, 95% lower bound "
            f"{record['lower']:.4f}x, needed {record['required']:.4f}x: {'kept' if record['kept'] else 'not kept'}"
        )
    else:
        reported = sum(anchor.values()) / speedup
    record |= {"case_ms": cases, "speedup": speedup, "reported_ms": reported, "pairs": pairs}
    with (state / "bench.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    for case_id, milliseconds in sorted(cases.items()):
        print(f"case_ms: {case_id} {milliseconds:.6f}")
    if "paired" in record:
        print(f"paired: {record['paired']}")
    print(f"mean_case_speedup: {speedup:.6f}")
    if reported is None:
        return 1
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

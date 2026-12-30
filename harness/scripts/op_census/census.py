# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A point's census: every GPU activity of every captured window, by phase, operator class and kernel.

Times are per rank: a sum over ranks divided by the number of ranks, so a TP point reads as one GPU. Shares are of
summed activity time (two kernels on concurrent streams both count), not of wall time; ``busy_us`` is the wall-time
union per rank, for the share of the window the GPU was busy at all.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable

from .classify import op_class
from .trace import RankTrace

NO_STEP = "(no step)"
UNMATCHED = "(no launch record)"


# A single call this much longer than its kernel's median, and longer than STALL_MIN_US, is the GPU stalled (a call
# of tens of seconds while host memory is under pressure), not work: it is listed under "stalls" and left out of every
# time and share.
STALL_FACTOR = 50.0
STALL_MIN_US = 1_000_000.0

HOST_COPY = re.compile(r"DtoH|HtoD|Device -> Host|Host -> Device")


def move_cache_traffic(steps: list) -> float:
    """Host-cache traffic launched after a step's span and before a prefill step - the new request's cached prefix
    loaded back to the GPU, pages written back to the host to make room for it - is that prefill's work, not the
    step whose span it follows. It moves to the prefill step as ``before``; returns the activity time moved."""
    moved_us = 0.0
    for s, nxt in zip(steps, steps[1:]):
        if nxt.phase not in ("prefill", "mixed"):
            continue
        keep, move = [], []
        for a in s.activities:
            kind, name, _ts, _dur, how = a
            traffic = op_class(kind, name) == "kv_cache" or (kind == "memcpy" and HOST_COPY.search(name))
            (move if how == "tail" and traffic else keep).append(a)
        if move:
            s.activities = keep
            nxt.activities = nxt.activities + [(*a[:4], "before") for a in move]
            moved_us += sum(a[3] for a in move)
    return moved_us


def _medians(windows) -> dict:
    durs = defaultdict(list)
    for _, ranks in windows:
        for rt in ranks:
            for s in rt.steps:
                for kind, name, _ts, dur, _how in s.activities:
                    durs[(kind, name)].append(dur)
            for kind, name, _ts, dur in (*rt.no_step, *rt.unmatched):
                durs[(kind, name)].append(dur)
    return {k: statistics.median(v) for k, v in durs.items()}


def build(point: dict, windows: Iterable[tuple[str, list[RankTrace]]]) -> dict:
    """``windows``: (window name, its ranks' traces). Returns the census dict ``report`` renders."""
    windows = list(windows)
    median = _medians(windows)
    stalls = []

    def stalled(kind, name, dur, where):
        if dur > STALL_MIN_US and dur > STALL_FACTOR * median[(kind, name)]:
            stalls.append({"where": where, "name": name, "us": dur})
            return True
        return False

    kern = defaultdict(lambda: {"calls": 0, "us": 0.0, "durs": []})  # (phase, cls, kind, name)
    phase_steps = Counter()  # steps on rank 0
    phase_stage = defaultdict(Counter)  # phase -> stage -> steps
    phase_tokens = Counter()
    phase_bs = defaultdict(list)
    window_rows = []
    tail_us = 0.0
    moved_us = 0.0
    nranks_all = 0
    empty_steps = Counter()
    for wname, ranks in windows:
        nranks_all = max(nranks_all, len(ranks))
        rows = []
        for r, rt in enumerate(ranks):
            act_us = 0.0
            moved_us += move_cache_traffic(rt.steps)
            for s in rt.steps:
                if r == 0:
                    phase_steps[s.phase] += 1
                    phase_stage[s.phase][s.stage] += 1
                    phase_tokens[s.phase] += s.tokens
                    phase_bs[s.phase].append(s.bs)
                had_work = bool(s.activities)
                s.activities = [
                    a
                    for a in s.activities
                    if not stalled(a[0], a[1], a[3], f"{wname}/rank{r}/step{s.index} {s.stage}")
                ]
                if not had_work and s.phase in ("decode", "prefill", "mixed"):
                    empty_steps[s.phase] += 1
                for kind, name, _ts, dur, how in s.activities:
                    rec = kern[(s.phase, op_class(kind, name), kind, name)]
                    rec["calls"] += 1
                    rec["us"] += dur
                    rec["durs"].append(dur)
                    act_us += dur
                    # Work launched after the step's span (vLLM's sample_tokens, a fused draft after verify) is the
                    # step's tail.
                    if how == "tail":
                        tail_us += dur
            for label, acts in ((NO_STEP, rt.no_step), (UNMATCHED, rt.unmatched)):
                for kind, name, _ts, dur in acts:
                    if stalled(kind, name, dur, f"{wname}/rank{r} {label}"):
                        continue
                    rec = kern[(label, op_class(kind, name), kind, name)]
                    rec["calls"] += 1
                    rec["us"] += dur
                    rec["durs"].append(dur)
                    act_us += dur
            rows.append({"window_us": rt.window_us, "busy_us": rt.busy_us, "activity_us": act_us})
        window_rows.append(rows)
    n = max(nranks_all, 1)
    phase_us = Counter()
    for (phase, *_), rec in kern.items():
        phase_us[phase] += rec["us"]
    all_us = sum(phase_us.values()) or 1.0
    kernels = []
    ops = defaultdict(lambda: {"calls": 0, "us": 0.0, "kernels": 0})
    for (phase, cls, _kind, name), rec in kern.items():
        steps = phase_steps.get(phase) or 0
        kernels.append(
            {
                "phase": phase,
                "op_class": cls,
                "name": name,
                "calls_per_step": rec["calls"] / n / steps if steps else None,
                "us_per_step": rec["us"] / n / steps if steps else None,
                "p50_us": statistics.median_high(rec["durs"]),
                "share_of_phase": rec["us"] / phase_us[phase] if phase_us[phase] else 0.0,
                "share_of_all": rec["us"] / all_us,
            }
        )
        o = ops[(phase, cls)]
        o["calls"] += rec["calls"]
        o["us"] += rec["us"]
        o["kernels"] += 1
    kernels.sort(key=lambda k: (k["phase"], -k["share_of_phase"]))
    op_rows = []
    for (phase, cls), o in ops.items():
        steps = phase_steps.get(phase) or 0
        op_rows.append(
            {
                "phase": phase,
                "op_class": cls,
                "distinct_kernels": o["kernels"],
                "us_per_rank": o["us"] / n,
                "calls_per_step": o["calls"] / n / steps if steps else None,
                "us_per_step": o["us"] / n / steps if steps else None,
                "share_of_phase": o["us"] / phase_us[phase] if phase_us[phase] else 0.0,
                "share_of_all": o["us"] / all_us,
            }
        )
    op_rows.sort(key=lambda o: (o["phase"], -o["us_per_rank"]))
    phases = {}
    for phase, us in phase_us.items():
        bs = phase_bs.get(phase) or []
        phases[phase] = {
            "steps": phase_steps.get(phase, 0),
            "stages": dict(phase_stage.get(phase, {})),
            "us_per_rank": us / n,
            "share_of_all": us / all_us,
            "us_per_step": us / n / phase_steps[phase] if phase_steps.get(phase) else None,
            "tokens": phase_tokens.get(phase, 0),
            "bs_median": statistics.median(bs) if bs else None,
        }
    graph_launches = sum(rt.graph_launches for _, ranks in windows for rt in ranks)
    graph_empty = sum(rt.graph_launches_empty for _, ranks in windows for rt in ranks)
    after_last = sum(rt.steps_after_last_record for _, ranks in windows for rt in ranks)
    kept_steps = sum(len(rt.steps) for _, ranks in windows for rt in ranks)
    # Spread of activity time across the ranks of one window (windows differ in load, ranks should not).
    spreads = []
    for rows in window_rows:
        acts = [r["activity_us"] for r in rows]
        if len(acts) > 1 and min(acts) > 0:
            spreads.append(max(acts) / min(acts) - 1)
    checks = {
        "ranks": n,
        "unmatched_share": phase_us.get(UNMATCHED, 0.0) / all_us,
        "no_step_share": phase_us.get(NO_STEP, 0.0) / all_us,
        "tail_share": tail_us / all_us,
        "cache_traffic_moved_share": moved_us / all_us,
        "rank_activity_spread": max(spreads) if spreads else None,
        "steps_without_gpu_work": dict(empty_steps),
        "stalls": len(stalls),
        "stall_us_per_rank": sum(x["us"] for x in stalls) / n,
        "busy_share": (
            sum(r["busy_us"] for rows in window_rows for r in rows)
            / (sum(r["window_us"] for rows in window_rows for r in rows) or 1.0)
        ),
        # A launch whose graph's kernels are all missing (ROCm graph packet capture): decode is then undercounted.
        "graph_launches": graph_launches,
        "graph_launches_without_kernels": graph_empty / graph_launches if graph_launches else 0.0,
        # Steps after the profiler stopped recording GPU work (its buffer filled), left out of every number.
        "steps_after_last_record": after_last,
        "steps_after_last_record_share": after_last / (after_last + kept_steps) if after_last else 0.0,
    }
    return {
        "point": point,
        "windows": [name for name, _ in windows],
        "phases": phases,
        "ops": op_rows,
        "kernels": kernels,
        "checks": checks,
        "stalls": sorted(stalls, key=lambda x: -x["us"]),
    }

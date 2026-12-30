# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""op_census's reading of one rank's trace, on synthetic events, CPU only."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from op_census import trace


def event(cat: str, name: str, ts: int, dur: int = 50, **args) -> dict:
    return {"ph": "X", "cat": cat, "name": name, "pid": 1, "tid": 1, "ts": ts, "dur": dur, "args": args}


def test_a_graph_whose_kernels_are_missing_is_counted_where_no_kernel_launch_lost_its_record():
    """A prefill launched eagerly and two decode steps replaying graphs whose kernels the profiler missed: the decode
    steps stay and their graphs count as empty. Only a kernel launched after the last recorded work and itself
    unrecorded shows the profiler stopped (its buffer filled): then the steps after that work are left out."""
    events = [event("user_annotation", "step[EXTEND bs=1 toks=8192]", 0)]
    events += [event("cuda_runtime", "hipLaunchKernel", 10, 5, correlation=1)]
    events += [event("kernel", "prefill_kernel", 20, 5, correlation=1) | {"pid": 0, "tid": 7}]
    for i, ts in enumerate((200, 400), 2):
        events += [event("user_annotation", "step[DECODE bs=1 toks=1]", ts)]
        events += [event("cuda_runtime", "hipGraphLaunch", ts + 10, 5, correlation=i)]
    missing = trace.analyse(events)
    assert (len(missing.steps), missing.steps_after_last_record) == (3, 0)
    assert (missing.graph_launches, missing.graph_launches_empty) == (2, 2)
    stopped = trace.analyse(events + [event("cuda_runtime", "hipLaunchKernel", 420, 5, correlation=4)])
    assert (len(stopped.steps), stopped.steps_after_last_record, stopped.graph_launches) == (1, 2, 0)


def test_vllm_steps_are_read_with_or_without_its_detailed_annotation():
    simple = "execute_context_1(16)_generation_4(4)"
    detailed = "execute_20_context_1(sq16sk16sqsq256sqsk256)_generation_4(sq4sk1000sqsq4sqsk1000)"
    for name in (simple, detailed):
        assert trace.step_of({"cat": "user_annotation", "name": name}) == {
            "framework": "vllm",
            "stage": "MIXED",
            "bs": 5,
            "tokens": 20,
        }

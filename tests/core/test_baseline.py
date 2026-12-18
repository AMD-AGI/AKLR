# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""A Baseline's profile: how a call is timed."""

import time

import torch
import torch.distributed as dist

from aklr.core.operator import Operator
from aklr.core.operator.baseline import MAX_ROTATED_COPIES, WARMUP_CALLS
from tests.fake_op.operator import Sum
from tests.machine import in_processes, needs_gpu, needs_gpus

ROWS = 2**20  # 32 MB an input: a timing rotates through 16 copies of them, not through millions


@needs_gpu
def test_a_timed_call_is_given_its_inputs_as_they_were_made():
    """A tensor's strides are a part of what is timed: an engine may hold a weight with its rows further
    apart than their length, and its own code may be faster or slower on such a one.
    """
    apart = torch.randn(ROWS, 16, device="cuda")[:, :8]  # a row 16 values from the last, 8 long
    seen = []

    def fn(a, b):
        seen.append((a.stride(), a.is_contiguous(), b.is_contiguous()))
        return a + b

    Sum.baseline().profile(fn, {"a": apart, "b": torch.randn(ROWS, 8, device="cuda")})
    assert set(seen) == {((16, 1), False, True)}


@needs_gpu
def test_small_inputs_are_timed_on_a_bounded_number_of_copies():
    """Inputs of 64 bytes fill the rotating buffer with millions of copies: the most allowed are taken."""
    calls = []

    def fn(a, b):
        calls.append(a)
        return a + b

    Sum.baseline().profile(fn, {"a": torch.randn(1, 8, device="cuda"), "b": torch.randn(1, 8, device="cuda")})
    assert len(calls) == WARMUP_CALLS + MAX_ROTATED_COPIES  # the calls warming up, then the graph's


def timed(operator: type[Operator]) -> float:
    """In a rank: when the baseline's profile of a function was done, rank 1 slow to capture it."""

    def double(x: torch.Tensor) -> torch.Tensor:
        time.sleep(0.2 * (dist.get_rank() == 1))  # some 8 seconds over the calls warmed up and captured
        return x * 2

    operator.baseline().profile(double, {"x": torch.randn(ROWS, 8, device="cuda")})
    return time.time()


@needs_gpus(2)
def test_the_ranks_of_an_operator_several_gpus_compute_start_a_timing_together(dist_operator):
    done, done_late = in_processes(timed, dist_operator, [0, 1])
    assert abs(done - done_late) < 2  # rank 0 waited for rank 1 before it replayed

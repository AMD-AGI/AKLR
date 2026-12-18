# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""An operator several GPUs compute together: how many they are is an axis of its workloads."""

import pytest
import torch

from aklr.core.operator import DistOperator, FixedValue, Reference
from tests.fake_op.dist_operator import AllSum
from tests.fake_op.kernels import dist_workload


def with_ranks(ranks: dict | None) -> dict:
    """A workload of AllSum as JSON, its ranks written as given, or left out."""
    data = dist_workload(1)
    data["axes"].pop("ranks")
    return data | {"axes": data["axes"] | ({"ranks": ranks} if ranks else {})}


def in_a_group_of(monkeypatch, ranks: int) -> None:
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: ranks)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)


def test_how_many_gpus_is_an_axis_of_a_workload():
    read = AllSum.workload_from_json(with_ranks({"fixed": 8}))
    assert read.axes["ranks"] == FixedValue(size=8)
    assert AllSum.is_fixed(read)
    assert read.to_json() == with_ranks({"fixed": 8})


def test_a_workload_that_leaves_it_out_is_not_fixed_in_full():
    with pytest.raises(ValueError, match="needs a trace"):
        AllSum.workload_from_json(with_ranks(None))


@pytest.mark.parametrize("ranks", [None, {"range": [2, 8]}])
def test_a_workload_with_a_trace_still_needs_it_as_one_size(ranks):
    with pytest.raises(ValueError, match="ranks"):
        AllSum.workload_from_json(with_ranks(ranks) | {"traces": ["traces/x.json"]})


def test_a_call_reads_it_off_the_group_and_is_one_without_a_group(monkeypatch):
    call = {"x": torch.zeros(4, 8)}
    assert AllSum.workload_from_call(call).axes["ranks"] == FixedValue(size=1)
    in_a_group_of(monkeypatch, 4)
    assert AllSum.workload_from_call(call).axes["ranks"] == FixedValue(size=4)


def test_calls_of_other_numbers_of_gpus_have_other_fingerprints(monkeypatch):
    call = {"x": torch.zeros(4, 8)}
    alone = AllSum.fingerprint(call)
    in_a_group_of(monkeypatch, 4)
    assert AllSum.fingerprint(call) != alone


@pytest.mark.parametrize(("ranks", "contained"), [(4, True), (8, False)])
def test_a_workload_contains_a_call_of_as_many_gpus(monkeypatch, ranks, contained):
    in_a_group_of(monkeypatch, 4)
    made = AllSum.workload_from_call({"x": torch.zeros(4, 8)})
    assert AllSum.workload_from_json(with_ranks({"fixed": ranks})).contains(made) is contained


def test_the_inputs_of_a_workload_are_one_gpus_and_made_where_as_many_compute(monkeypatch):
    of_8 = AllSum.workload_from_json(with_ranks({"fixed": 8}))
    with pytest.raises(ValueError):
        AllSum.inputs_from_workload(of_8, seed=0)
    in_a_group_of(monkeypatch, 8)
    assert [group["x"].shape for group in AllSum.inputs_from_workload(of_8, seed=0)] == [(4, 8)]


def test_its_reference_and_baseline_are_those_of_several_gpus():
    class OfOneGpu(Reference):
        def run(self, x):
            return x

    class Base(DistOperator):  # one that sets neither is no operator yet
        pass

    with pytest.raises(TypeError, match="DistReference"):

        class Wrong(Base):
            reference = OfOneGpu

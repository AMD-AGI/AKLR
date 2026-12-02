# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Dispatch on a contract whose size axis has an open top (open_above=16, open_top=64 on gemm's m): a call in
(16, 64] is served by the kernel measured at 16 and 64 only if both qualify; sizes up to 16 and past 64 stay exact."""

import pytest
import torch

from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.builder import BuilderRegistry
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher
from tests.op_case import GEMM_KERNEL_SOURCE, OpCase


def open_gemm():
    contract = ContractRegistry.default().get("gemm@1.0")
    m = contract.axes["m"].model_copy(update={"open_above": 16, "open_top": 64})
    fields = {name: getattr(contract, name) for name in OpContract.model_fields}
    return OpContract(**(fields | {"axes": {**contract.axes, "m": m}}))


def dispatcher_for(builder_registry, measured, min_speedup=1.0):
    """gemm served by one schema with a workload per (m, speedup) in ``measured``."""
    contract = open_gemm()
    schema = OpCase.of("gemm@1.0").schema(GEMM_KERNEL_SOURCE)
    w = schema.workloads[0]
    workloads = tuple(
        w.model_copy(update={"axes": {**w.axes, "m": m}, "accuracy": "passed", "speedup": s})
        for m, s in measured
    )
    schema = schema.model_copy(update={"workloads": workloads})
    table = DispatchTable.from_schemas(
        contract,
        torch.device("cpu"),
        [(schema, builder_registry.build(schema), workloads)],
        min_speedup=min_speedup,
    )
    table.warmed_keys.update(table.runnables)
    dispatcher = KernelDispatcher(contract)
    dispatcher.set_table(table)
    return dispatcher


def call_at(m):
    case = OpCase.of("gemm@1.0")
    case = OpCase(case.point.model_copy(update={"axes": {**case.point.axes, "m": m}}))
    return case.call(case.inputs())


@pytest.mark.parametrize("m", [17, 32, 64])
def test_a_call_in_the_open_range_is_served_when_anchor_and_top_qualify(builder_registry: BuilderRegistry, m):
    dispatcher = dispatcher_for(builder_registry, [(16, 2.0), (64, 2.0)])
    call = call_at(m)
    result = dispatcher.dispatch(call)
    assert isinstance(result, torch.Tensor)
    torch.testing.assert_close(result, call["a"] @ call["b"].mT, rtol=0, atol=0)


@pytest.mark.parametrize(
    "measured, reason",
    [([(16, 2.0), (64, 0.5)], FallbackReason.NOT_QUALIFIED), ([(16, 2.0)], FallbackReason.NO_WORKLOAD)],
    ids=["top_too_slow", "no_top"],
)
def test_a_call_in_the_open_range_falls_back_without_a_qualifying_top(builder_registry, measured, reason):
    assert dispatcher_for(builder_registry, measured).dispatch(call_at(32)) is reason


@pytest.mark.parametrize("m", [8, 128])
def test_sizes_outside_the_open_range_stay_exact(builder_registry, m):
    dispatcher = dispatcher_for(builder_registry, [(16, 2.0), (64, 2.0)])
    assert dispatcher.dispatch(call_at(m)) is FallbackReason.NO_WORKLOAD


def test_the_anchor_alone_serves_only_itself(builder_registry):
    dispatcher = dispatcher_for(builder_registry, [(16, 2.0)])
    assert isinstance(dispatcher.dispatch(call_at(16)), torch.Tensor)
    assert dispatcher.dispatch(call_at(17)) is FallbackReason.NO_WORKLOAD

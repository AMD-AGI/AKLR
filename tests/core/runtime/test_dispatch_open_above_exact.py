# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A committed schema with only exact workloads inside (open_above, open_top] (#402's decode graph sizes 272-512)
serves its sizes exactly while its contract stays closed; opening the contract re-keys those workloads to open_top,
so the schema no longer loads (schema rule E10) instead of being served at sizes it was not measured at."""

from pathlib import Path

import pytest
import torch

from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.builder import BuilderRegistry
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher
from tests.op_case import GEMM_KERNEL_SOURCE, OpCase

EXACT_IN_RANGE = (32, 48)  # inside (16, 64], neither the anchor nor the top


def gemm(opened):
    contract = ContractRegistry.default().get("gemm@1.0")
    if not opened:
        return contract
    m = contract.axes["m"].model_copy(update={"open_above": 16, "open_top": 64})
    fields = {name: getattr(contract, name) for name in OpContract.model_fields}
    return OpContract(**(fields | {"axes": {**contract.axes, "m": m}}))


def exact_schema():
    schema = OpCase.of("gemm@1.0").schema(GEMM_KERNEL_SOURCE)
    w = schema.workloads[0]
    workloads = tuple(
        w.model_copy(update={"axes": {**w.axes, "m": m}, "accuracy": "passed", "speedup": 2.0})
        for m in EXACT_IN_RANGE
    )
    return schema.model_copy(update={"workloads": workloads})


def call_at(m):
    case = OpCase.of("gemm@1.0")
    case = OpCase(case.point.model_copy(update={"axes": {**case.point.axes, "m": m}}))
    return case.call(case.inputs())


def test_a_closed_contract_serves_exact_workloads_inside_the_range_exactly(builder_registry: BuilderRegistry):
    contract, schema = gemm(opened=False), exact_schema()
    assert contract.schema_errors(Path(f"gemm/{schema.relative_path()}"), schema) == []
    table = DispatchTable.from_schemas(
        contract,
        torch.device("cpu"),
        [(schema, builder_registry.build(schema), schema.workloads)],
        min_speedup=1.0,
    )
    table.warmed_keys.update(table.runnables)
    dispatcher = KernelDispatcher(contract)
    dispatcher.set_table(table)
    for m in EXACT_IN_RANGE:
        assert isinstance(dispatcher.dispatch(call_at(m)), torch.Tensor)
    for m in (40, 64):
        assert dispatcher.dispatch(call_at(m)) is FallbackReason.NO_WORKLOAD


@pytest.mark.parametrize("m", EXACT_IN_RANGE)
def test_opening_the_contract_reports_its_exact_workloads_inside_the_range(m):
    contract, schema = gemm(opened=True), exact_schema()
    errors = contract.schema_errors(Path(f"gemm/{schema.relative_path()}"), schema)
    assert any(f"m={m}" in e and "open range (16, 64]" in e for e in errors), errors

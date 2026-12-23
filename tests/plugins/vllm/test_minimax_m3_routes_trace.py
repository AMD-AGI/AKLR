# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's MoE ops on the routes trace of the daily e2e's server (assets/traces/minimax_m3): every width a schema
lists takes served calls, and a call's tensors agree."""

from pathlib import Path

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.validation import traces
from aklr.plugins.vllm.models.minimax_m3.moe_half.trace import GLUE_ROWS
from aklr.plugins.vllm.models.minimax_m3.trace_inputs import mxfp8_copy, routes

ROOT = Path(__file__).resolve().parents[3]
TRACE = "minimax_m3/tp4-mi355x-daily-routes"
OPS = ("moe_half", "moe_wide")


def _schemas(op):
    registry = ContractRegistry.default()
    paths = sorted((ROOT / "aklr/plugins/vllm/models/minimax_m3" / op / "impls").rglob("*.json"))
    assert paths
    for path in paths:
        schema = registry.parse_schema(path.read_bytes(), str(path))
        yield schema, registry.get(schema.contract_id)


def _calls(op, rows):
    schema, contract = next(_schemas(op))
    workload = next(w for w in schema.workloads if w.axes["n_tokens"] == rows)
    return schema, contract, traces.workload_calls(ROOT, schema, contract, workload.axes, 3)


@pytest.mark.parametrize("op", OPS)
def test_every_width_a_schema_lists_takes_served_calls_of_its_rows(op):
    for schema, contract in _schemas(op):
        assert TRACE in traces.schemas(ROOT)[schema.name]
        for workload in schema.workloads:
            calls = traces.workload_calls(ROOT, schema, contract, workload.axes, 3)
            assert calls, f"{schema.name}: no trace call at {workload.axes}"
            assert all(call["axes"]["n_tokens"] == workload.axes["n_tokens"] for call in calls)
            assert all(call["axes"].items() >= workload.axes.items() for call in calls)


def test_the_glues_widths_are_the_decode_halfs_and_the_wider_ones_the_wide_ops():
    header, steps = traces.read(ROOT, TRACE)
    half, wide = (traces.adapter(next(_schemas(op))[0], next(_schemas(op))[1]) for op in OPS)
    assert {c["axes"]["n_tokens"] for c in half.calls(header, steps)} == {
        len(s) for s in steps if len(s) < GLUE_ROWS
    }
    assert {c["axes"]["n_tokens"] for c in wide.calls(header, steps)} == {
        len(s) for s in steps if len(s) > GLUE_ROWS
    }


@pytest.mark.parametrize("rows", [8, 64, 136])
def test_a_decode_half_calls_routes_layout_and_rows_copy_agree(rows):
    schema, contract, calls = _calls("moe_half", rows)
    call = calls[len(calls) // 2]
    op = traces.adapter(schema, contract)
    tensors = op.tensors(call, torch.Generator().manual_seed(0))
    ids = torch.tensor(call["ids"])
    assert torch.equal(tensors["topk_ids"], ids.to(torch.int32))
    assert op.work(call) == ids.unique().numel() and str(op.work(call)) in op.describe(call)
    laid = routes(ids, tensors["topk_weights"], call["experts"])
    assert all(torch.equal(tensors[name], laid[name]) for name in laid)
    assert tensors["sorted_ids"].shape == (call["axes"]["sorted_rows"],)
    assert tensors["sorted_expert_ids"].shape == (call["axes"]["sorted_blocks"],)
    codes, scales = mxfp8_copy(tensors["hidden_states"])
    assert torch.equal(tensors["x_q"].view(torch.uint8), codes.view(torch.uint8))
    assert torch.equal(tensors["x_scale"].view(torch.uint8), scales.view(torch.uint8))
    width = schema.axes["model_dim"]
    assert width.lo == width.hi == call["model_dim"] and tensors["hidden_states"].shape == (
        rows,
        call["model_dim"],
    )


def test_a_wide_calls_bias_keeps_every_rows_experts_on_the_calls():
    schema, contract, calls = _calls("moe_wide", 384)
    op = traces.adapter(schema, contract)
    for call in calls:
        bias = op.tensors(call, torch.Generator().manual_seed(0))["correction_bias"]
        logits = torch.randn(384, call["experts"], generator=torch.Generator().manual_seed(1))
        chosen = (torch.sigmoid(logits) + bias).topk(4, dim=-1).indices
        assert set(chosen.unique().tolist()) == set(call["active"]) and op.work(call) == len(call["active"])

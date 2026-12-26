# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The gated DCP verify exchange's rows past 128 (Kimi-K3, DCP8): which schema of the contract serves which call."""

import json
from pathlib import Path

import torch

from aklr.core.contract import locate
from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.builder import Runnable, RunnableMetadata
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason

_GATED = "sglang/models/kimi_k3/impls/flydsl/kimi_k3_dcp_verify_exchange_tp_size8_gate_strided_rows_n_heads96_head_dim128/"


def _schema(name: str):
    """The committed schema, each row given a stand-in measurement: which rows it lists is what is checked, and the
    measuring bot writes the real values."""
    registry = ContractRegistry.default()
    root = Path(locate.op_module("aklr.plugins.sglang.models.kimi_k3", "contract").__file__).parents[3]
    parsed = json.loads((root / _GATED / name).read_bytes())
    workloads = [w | {"accuracy": "passed", "speedup": 1.5, "microseconds": 1.0} for w in parsed["workloads"]]
    contract = registry.for_schema_json(parsed)
    point = contract.point_from_json(parsed, workloads[0]["axes"])
    return contract.narrow(point, workloads=workloads, kernel=parsed["kernel"])


def _runnable(schema, tag: str) -> Runnable:
    metadata = RunnableMetadata(
        build_type=schema.kernel.language,
        contract_id=schema.contract_id,
        schema_name=schema.name,
        content_hash=schema.kernel.content_hash,
        misc={"tag": tag},
    )
    return Runnable(lambda **_: None, metadata)


def _call(rows: int):
    return {
        "part": torch.empty(rows, 96, 128, dtype=torch.bfloat16),
        "lse": torch.empty(rows, 96, dtype=torch.float32),
        "empty": torch.zeros(rows, dtype=torch.bool),
        "gate": torch.empty(rows, 12, 128, dtype=torch.bfloat16),
        "tp_size": 8,
        "base_e": True,
        "out": torch.empty(rows, 12, 128, dtype=torch.bfloat16),
        "storage": "strided_rows",  # as the route names it
    }


def test_rows_past_128_are_the_new_schemas_and_8_rows_stay_unserved(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    old, new = _schema("65c74df659fe0a47.json"), _schema("e2779e7b584d228e.json")
    contract = ContractRegistry.default().get("kimi_k3_dcp_verify_exchange@1.0")
    table = DispatchTable.from_schemas(
        contract,
        torch.device("cpu"),
        [(old, _runnable(old, "up_to_128"), old.workloads), (new, _runnable(new, "past_128"), new.workloads)],
        min_speedup=1.05,
    )
    for rows in (5, 10, 16, 64, 128):
        assert table.lookup(_call(rows))[2].metadata.misc == {"tag": "up_to_128"}
    for rows in (144, 256, 384):
        assert table.lookup(_call(rows))[2].metadata.misc == {"tag": "past_128"}
    # no point at 8 rows: the gated path adds a projection of every head ahead of the exchange there, in place of the
    # latent exchange that serves 8 rows, and the op's bench does not time that projection
    assert table.lookup(_call(8))[2] is FallbackReason.NO_WORKLOAD

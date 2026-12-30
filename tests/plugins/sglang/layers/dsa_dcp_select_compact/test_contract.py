# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DCP top-k tail's contract: its torch reference partitions the global top-k across the ranks, and
its sglang routes fall back for shapes outside the K3.1 DCP gfx950 call."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aklr.core.contract.registry import ContractRegistry
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.dsa_dcp_select_compact.contract import DSA_DCP_SELECT_COMPACT
from tests.op_case import OpCase

_SCHEMAS = (
    Path(__file__).resolve().parents[5] / "aklr/plugins/sglang/layers/dsa_dcp_select_compact/impls/flydsl"
)
ROUTES = {declared.target: declared.route for declared in hook.routes()}
TOPK_CALL = ROUTES["sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip.DcpTopKHip.__call__"]
REDUCE = ROUTES[
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm.dcp_a2a_lse_reduce"
]


def _reference():
    return OpCase.of(DSA_DCP_SELECT_COMPACT.contract_id).contract.reference


def _inputs(rank=0, world=8, rows=2, topk=2048, pages=128):
    gen = torch.Generator().manual_seed(7)
    scores = torch.randn(world, rows, topk, generator=gen)
    positions = (torch.arange(topk, dtype=torch.int32) * world + rank)[None, :].repeat(rows, 1)
    global_lens = torch.tensor([world * topk] * rows, dtype=torch.int32)
    page_table = torch.arange(pages, dtype=torch.int32)[None, :].repeat(rows, 1)
    return scores, positions, global_lens, page_table


def test_the_reference_keeps_each_global_winner_on_its_rank():
    """With every rank's candidates valid and page_table[row, p] = p, the ranks' counts sum to topk."""
    world, rows, topk = 8, 2, 2048
    scores, _, _, page_table = _inputs(world=world, rows=rows, topk=topk)
    total = torch.zeros(rows, dtype=torch.int32)
    for rank in range(world):
        _, positions, global_lens, _ = _inputs(rank=rank, world=world, rows=rows, topk=topk)
        out = _reference().reference(
            scores=scores,
            positions=positions,
            global_lens=global_lens,
            page_table=page_table,
            page_size=64,
            rank=rank,
        )
        counts = out["counts"]
        total += counts
        for row in range(rows):
            n = int(counts[row])
            assert all(0 <= s < topk for s in out["local_slots"][row, :n].tolist())
            assert all(s == -1 for s in out["local_slots"][row, n:].tolist())
    assert total.tolist() == [topk] * rows


def test_the_reference_handles_short_prefixes_and_no_valid_keys():
    world, rows, topk = 8, 1, 2048
    scores, _, _, page_table = _inputs(world=world, rows=rows, topk=topk)
    positions = (torch.arange(topk, dtype=torch.int32) * world)[None, :]
    for gl, expected_count in ((0, 0), (3, 1)):
        out = _reference().reference(
            scores=scores,
            positions=positions,
            global_lens=torch.tensor([gl], dtype=torch.int32),
            page_table=page_table,
            page_size=64,
            rank=0,
        )
        assert int(out["counts"][0]) == expected_count
        assert out["local_slots"][0, :].tolist().count(-1) == topk - expected_count


def test_the_topk_route_falls_back_for_the_cpu_call():
    """A call outside gfx950 / CUDA is left with sglang (the route's own checks decline it before any op)."""
    rows = 2
    args = dict(
        logits=torch.zeros((rows, 8192), dtype=torch.float32),
        local_lens=torch.zeros(rows, dtype=torch.int32),
        global_lens=torch.zeros(rows, dtype=torch.int32),
        page_table=torch.zeros((rows, 8), dtype=torch.int32),
        slots=torch.zeros((rows, 2048), dtype=torch.int32),
        out_len=torch.zeros(rows, dtype=torch.int32),
    )
    assert TOPK_CALL(SimpleNamespace(page_size=64), **args) is FallbackReason.OUT_OF_CONTRACT


def test_the_reduce_route_falls_back_off_shape():
    part = torch.zeros((5, 96, 512), dtype=torch.bfloat16)
    lse = torch.zeros((5, 96), dtype=torch.float32)
    group = SimpleNamespace(world_size=8, rank_in_group=0, ranks=list(range(8)))
    assert REDUCE(part, lse, group, comm_backend="a2a") is FallbackReason.OUT_OF_CONTRACT


def _schemas():
    registry = ContractRegistry.default()
    schemas = [
        registry.parse_schema(path.read_bytes(), str(path)) for path in sorted(_SCHEMAS.rglob("*.json"))
    ]
    assert schemas
    return schemas


@pytest.mark.parametrize(("rows", "pages"), [(32768, 128), (32769, 128), (65536, 8192), (65536, 65536)])
def test_the_contract_takes_any_size_in_its_axes(rows, pages):
    """The 32-bit addressing bounds (world * rows * topk and rows * pages words) are the FlyDSL kernel's, checked by
    its launcher, and a row count is served only where a workload names it: the operation itself does not stop there."""
    (schema,) = _schemas()
    point = schema.point_with_contract_id({"n_rows": rows, "n_pages": pages}, schema.contract_id)
    assert point.axes["world"] == 8
    assert DSA_DCP_SELECT_COMPACT.domain.contains(point)


def test_no_served_call_reaches_the_kernels_strict_bounds():
    """The launcher asserts world * rows * topk < 2^29 and rows * pages < 2^29. A row count is served only where a
    workload names it, and pages take any size up to the axis' bound."""
    pages = DSA_DCP_SELECT_COMPACT.axes["n_pages"].hi
    for schema in _schemas():
        world, topk = schema.axes["world"].hi, schema.axes["topk"].hi
        for workload in schema.workloads:
            rows = workload.axes["n_rows"]
            assert world * rows * topk < 2**31 // 4 and rows * pages * 4 < 2**31, rows

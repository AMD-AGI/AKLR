# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""MiniMax-M3's call inputs that agree, as its ops' serving traces build them: routes and their sorted layout, rows
and their MXFP8 copy, a router bias keeping the routes on given experts."""

import pytest
import torch

from aklr.core.contract.semantics import DType, to_float32
from aklr.plugins.vllm.models.minimax_m3.trace_inputs import active_bias, mxfp8_copy, routes, sorted_rows

EXPERTS, TOPK = 128, 4


def _ids(rows, experts=EXPERTS, topk=TOPK, seed=2):
    generator = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randperm(experts, generator=generator)[:topk] for _ in range(rows)])


@pytest.mark.parametrize(("rows", "experts", "topk"), [(1, 8, 2), (24, 128, 4), (128, 128, 4), (384, 128, 4)])
def test_the_sorted_fields_are_the_routes_laid_out_as_aiters_sort(rows, experts, topk):
    ids = _ids(rows, experts, topk)
    weights = torch.rand(rows, topk, generator=torch.Generator().manual_seed(3))
    laid = routes(ids, weights, experts)
    assert torch.equal(laid["topk_ids"], ids.to(torch.int32)) and torch.equal(laid["topk_weights"], weights)
    assert laid["sorted_ids"].shape == (sorted_rows(rows, experts, topk),)
    assert laid["sorted_expert_ids"].shape == (sorted_rows(rows, experts, topk) // 16,)
    valid, n = laid["num_valid_ids"].tolist()
    assert n == rows and valid % 16 == 0 and valid <= sorted_rows(rows, experts, topk)
    sorted_ids, sorted_weights = laid["sorted_ids"][:valid], laid["sorted_weights"][:valid]
    pad = (topk << 24) | rows
    seen = set()
    for block in range(valid // 16):
        expert = int(laid["sorted_expert_ids"][block])
        entries, entry_weights = (
            sorted_ids[block * 16 : (block + 1) * 16],
            sorted_weights[block * 16 : (block + 1) * 16],
        )
        assert (entry_weights[entries == pad] == 0).all()
        real = entries[entries != pad]
        assert (real & 0xFFFFFF).tolist() == sorted((real & 0xFFFFFF).tolist())  # row order within an expert
        for entry, w in zip(real.tolist(), entry_weights[entries != pad].tolist()):
            row, slot = entry & 0xFFFFFF, entry >> 24
            assert int(ids[row, slot]) == expert and w == pytest.approx(float(weights[row, slot]))
            seen.add((row, slot))
    assert seen == {(r, s) for r in range(rows) for s in range(topk)}  # every route once
    assert (laid["sorted_ids"][valid:] == pad).all() and (laid["sorted_weights"][valid:] == 0).all()


@pytest.mark.parametrize(("rows", "entries"), [(8, 2080), (16, 2112), (136, 2592), (255, 3072)])
def test_the_sorted_buffers_are_as_long_as_the_contracts_sorted_rows(rows, entries):
    assert sorted_rows(rows, EXPERTS, TOPK) == (rows * TOPK + EXPERTS * 16 - TOPK + 15) // 16 * 16 == entries


def test_the_codes_and_scales_are_the_rows_rounded_to_mxfp8():
    rows = torch.randn(24, 512, generator=torch.Generator().manual_seed(0)).to(torch.bfloat16)
    codes, scales = mxfp8_copy(rows)
    assert codes.dtype == torch.float8_e4m3fn and codes.shape == rows.shape
    assert scales.dtype == torch.float8_e8m0fnu and scales.shape == (24, 512 // 32)
    decoded = to_float32(codes, DType.FLOAT8_E4M3FN).unflatten(-1, (-1, 32))
    scale = to_float32(scales, DType.FLOAT8_E8M0).unsqueeze(-1)
    # each block's scale the least power of two that puts its largest value within e4m3's 448: that value's code
    # past 224, or 224 rounded down to
    largest = decoded.abs().amax(dim=-1)
    assert ((largest >= 224) & (largest <= 448)).all()
    # every value within half an e4m3 step of the row: 2**-4 of it, or the smallest subnormal step's half
    error = (decoded * scale).flatten(-2) - rows.float()
    assert (
        error.abs() <= rows.float().abs() / 16 + scale.flatten(-2).repeat_interleave(32, dim=-1) * 2**-10
    ).all()


def _route(bias, rows, seed=1):
    """A sigmoid router's top-k of N(0, 1) logits with ``bias`` for the selection."""
    logits = torch.randn(rows, EXPERTS, generator=torch.Generator().manual_seed(seed))
    return (torch.sigmoid(logits) + bias).topk(TOPK, dim=-1).indices


@pytest.mark.parametrize(("active", "rows"), [(101, 384), (40, 64), (TOPK, 16)])
def test_every_row_routes_within_the_given_experts_and_the_routes_read_them_all(active, rows):
    experts = torch.randperm(EXPERTS, generator=torch.Generator().manual_seed(5))[:active].tolist()
    bias = active_bias(EXPERTS, experts, torch.Generator().manual_seed(0))
    assert bias.shape == (EXPERTS,) and bias.dtype == torch.float32
    assert set(_route(bias, rows).unique().tolist()) == set(experts)


def test_the_bias_offsets_are_the_generators_draw():
    a, b = (active_bias(EXPERTS, range(64), torch.Generator().manual_seed(seed)) for seed in (0, 1))
    assert not torch.equal(a, b) and torch.equal((a < -1), (b < -1))
    assert (a[:64].abs() <= 1 / 64).all() and (a[64:] == -2).all()

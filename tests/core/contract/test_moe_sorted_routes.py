# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, MoeSortedRoutesDistribution, contains, moe_sorted_layout

FIELDS = ("topk_ids", "topk_weights", "sorted_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids")


def _length(rows, experts, topk, block_m=16):
    # aiter's moe_sorting buffers: rows x topk entries, each expert's padding, whole blocks
    return -(-(rows * topk + experts * block_m - topk) // block_m) * block_m


def draw(rows, experts, topk, seed=2):
    length = _length(rows, experts, topk)
    shapes = {
        "topk_ids": (rows, topk),
        "topk_weights": (rows, topk),
        "sorted_ids": (length,),
        "sorted_weights": (length,),
        "sorted_expert_ids": (length // 16,),
        "num_valid_ids": (2,),
    }
    return {
        field: MoeSortedRoutesDistribution(field=field, rows=rows, experts=experts, topk=topk).sample(
            shapes[field],
            DType.INT32 if "weights" not in field else DType.FLOAT32,
            torch.Generator().manual_seed(seed),
        )
        for field in FIELDS
    }


@pytest.mark.parametrize(("rows", "experts", "topk"), [(1, 8, 2), (24, 128, 4), (128, 128, 4), (192, 128, 4)])
def test_the_sorted_fields_are_the_routes_laid_out_as_aiters_sort(rows, experts, topk):
    drawn = draw(rows, experts, topk)
    ids, weights = drawn["topk_ids"], drawn["topk_weights"]
    assert all(len(set(row.tolist())) == topk for row in ids)  # distinct experts a row
    valid, n = drawn["num_valid_ids"].tolist()
    assert n == rows and valid % 16 == 0
    sorted_ids, sorted_weights = drawn["sorted_ids"][:valid], drawn["sorted_weights"][:valid]
    pad = (topk << 24) | rows
    seen = set()
    for block in range(valid // 16):
        expert = int(drawn["sorted_expert_ids"][block])
        entries = sorted_ids[block * 16 : (block + 1) * 16]
        real = entries[entries != pad]
        assert (sorted_weights[block * 16 : (block + 1) * 16][entries == pad] == 0).all()
        rows_ = (real & 0xFFFFFF).tolist()
        assert rows_ == sorted(rows_)  # row order within an expert
        for entry, w in zip(
            real.tolist(), sorted_weights[block * 16 : (block + 1) * 16][entries != pad].tolist()
        ):
            row, slot = entry & 0xFFFFFF, entry >> 24
            assert int(ids[row, slot]) == expert and w == pytest.approx(float(weights[row, slot]))
            seen.add((row, slot))
    assert seen == {(r, s) for r in range(rows) for s in range(topk)}  # every route once
    assert (drawn["sorted_ids"][valid:] == pad).all() and (drawn["sorted_weights"][valid:] == 0).all()


def test_every_field_of_a_call_is_drawn_alike_whatever_the_generator():
    a, b = draw(64, 128, 4, seed=1), draw(64, 128, 4, seed=9)
    assert all(torch.equal(a[field], b[field]) for field in FIELDS)


def test_the_drawn_fields_are_in_the_domain_and_a_stray_id_is_not():
    drawn = draw(40, 128, 4)
    for field in FIELDS:
        spec = {"kind": "moe_sorted_routes", "field": field, "rows": 40, "experts": 128, "topk": 4}
        assert contains(spec, drawn[field], DType.INT32)
    spec = {"kind": "moe_sorted_routes", "field": "topk_ids", "rows": 40, "experts": 128, "topk": 4}
    assert not contains(spec, torch.full((40, 4), 128, dtype=torch.int32), DType.INT32)


def test_the_layout_of_served_routes_is_the_same_function():
    """A served call's routes (a capture's ids and weights) laid out as the draw lays out its own."""
    drawn = draw(24, 128, 4)
    laid = moe_sorted_layout(drawn["topk_ids"], drawn["topk_weights"], 128, 16, _length(24, 128, 4))
    assert all(torch.equal(laid[field].to(drawn[field].dtype), drawn[field]) for field in laid)
    with pytest.raises(ValueError, match="sorted entries"):
        moe_sorted_layout(drawn["topk_ids"], drawn["topk_weights"], 128, 16, 32)


def test_the_draw_is_the_same_under_another_default_device():
    """A bench draws its inputs with the GPU as torch's default device: the routes stay the seeded CPU draw."""
    with torch.device("meta"):
        meta = MoeSortedRoutesDistribution(field="topk_ids", rows=24, experts=128, topk=4).sample(
            (24, 4), DType.INT32, None
        )
    assert meta.device.type == "meta" and tuple(meta.shape) == (24, 4)


def _routes(rows, experts, topk, active=0):
    dist = MoeSortedRoutesDistribution(field="topk_ids", rows=rows, experts=experts, topk=topk, active=active)
    return dist.sample((rows, topk), DType.INT32, torch.Generator().manual_seed(0))


def test_without_active_the_routes_are_the_uniform_draw():
    rows, experts, topk = 24, 128, 4
    generator = torch.Generator().manual_seed((rows * 1_000_003 + experts) * 1_009 + topk)
    before = torch.stack([torch.randperm(experts, generator=generator)[:topk] for _ in range(rows)])
    assert torch.equal(_routes(rows, experts, topk), before.to(torch.int32))
    assert torch.equal(_routes(rows, experts, topk, active=0), before.to(torch.int32))


@pytest.mark.parametrize(("rows", "active"), [(8, 18), (16, 29), (64, 40), (128, 54), (192, 67)])
def test_active_draws_the_routes_from_exactly_that_many_experts(rows, active):
    ids = _routes(rows, 128, 4, active)
    assert all(len(set(row.tolist())) == 4 for row in ids)
    assert ids.unique().numel() == active  # every expert of the subset, at as few rows as hold them
    uniform = _routes(rows, 128, 4).unique().numel()
    assert uniform > active  # the uniform draw reads more


@pytest.mark.parametrize(("rows", "active"), [(4, 20), (8, 32)])
def test_no_more_routes_than_active_are_each_a_distinct_expert(rows, active):
    assert _routes(rows, 128, 4, active).unique().numel() == rows * 4


def test_the_routes_past_the_subsets_first_take_are_drawn_from_all_of_it():
    """Each expert's routes past its first: the subset's experts alike, not the first rows' over again."""
    counts = torch.bincount(_routes(4096, 128, 4, 32).flatten(), minlength=128)
    hit = counts[counts > 0]
    assert hit.numel() == 32 and hit.min() > 0.8 * 4096 * 4 / 32 and hit.max() < 1.2 * 4096 * 4 / 32


def test_the_sorted_fields_follow_the_concentrated_routes():
    rows, experts, topk, active = 64, 128, 4, 40
    length = _length(rows, experts, topk)
    fields = {}
    for field, shape in (
        ("topk_ids", (rows, topk)),
        ("topk_weights", (rows, topk)),
        ("sorted_ids", (length,)),
    ):
        dist = MoeSortedRoutesDistribution(field=field, rows=rows, experts=experts, topk=topk, active=active)
        fields[field] = dist.sample(shape, DType.FLOAT32 if "weights" in field else DType.INT32, None)
    laid = moe_sorted_layout(fields["topk_ids"], fields["topk_weights"], experts, 16, length)
    assert torch.equal(laid["sorted_ids"].to(torch.int32), fields["sorted_ids"])


@pytest.mark.parametrize("active", [3, 129])
def test_an_active_count_outside_topk_to_experts_is_refused(active):
    with pytest.raises(ValueError, match="active"):
        _routes(8, 128, 4, active)

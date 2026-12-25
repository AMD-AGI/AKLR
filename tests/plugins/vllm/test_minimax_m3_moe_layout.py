# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.plugins.vllm.models.minimax_m3.moe_layout import moe_sorted_layout


def _length(rows, experts, topk, block_m=16):
    # aiter's moe_sorting buffers: rows x topk entries, each expert's padding, whole blocks
    return -(-(rows * topk + experts * block_m - topk) // block_m) * block_m


def _routes(rows, experts, topk, seed=2):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(experts, generator=g)[:topk] for _ in range(rows)]).to(torch.int32)
    return ids, torch.rand(rows, topk, generator=g)


@pytest.mark.parametrize(("rows", "experts", "topk"), [(1, 8, 2), (24, 128, 4), (128, 128, 4), (192, 128, 4)])
def test_the_layout_is_aiters_sort_of_the_routes(rows, experts, topk):
    ids, weights = _routes(rows, experts, topk)
    laid = moe_sorted_layout(ids, weights, experts, 16, _length(rows, experts, topk))
    valid, n = laid["num_valid_ids"].tolist()
    assert n == rows and valid % 16 == 0
    sorted_ids, sorted_weights = laid["sorted_ids"][:valid], laid["sorted_weights"][:valid]
    pad = (topk << 24) | rows
    seen, experts_seen = set(), []
    for block in range(valid // 16):
        expert = int(laid["sorted_expert_ids"][block])
        experts_seen.append(expert)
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
    assert experts_seen == sorted(experts_seen)  # ascending experts, none without a pick
    assert set(experts_seen) == set(ids.flatten().tolist())


def test_too_short_a_layout_raises():
    ids, weights = _routes(24, 128, 4)
    with pytest.raises(ValueError, match="sorted entries"):
        moe_sorted_layout(ids, weights, 128, 16, 32)

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""ExpertParallelTopkIdsDistribution: one expert-parallel rank's top-k ids."""

import pytest
import torch

from aklr.core.contract import semantics
from aklr.core.contract.semantics import DType, ExpertParallelTopkIdsDistribution


def test_a_rank_sees_its_own_experts_local_and_the_others_as_minus_one():
    distribution = ExpertParallelTopkIdsDistribution(local_experts=16, global_experts=128)
    ids = distribution.sample((4096, 4), DType.INT32, torch.Generator().manual_seed(0))
    assert ids.dtype == torch.int32 and distribution.contains(ids, DType.INT32)
    assert set(ids.unique().tolist()) == set(range(-1, 16))
    # 16 of 128 experts: about one route in eight is the rank's
    assert 0.1 < float((ids >= 0).float().mean()) < 0.15


def test_a_rank_holding_every_expert_draws_distinct_ids_without_minus_one():
    distribution = ExpertParallelTopkIdsDistribution(local_experts=8, global_experts=8)
    ids = distribution.sample((64, 4), DType.INT32, torch.Generator().manual_seed(1))
    assert (ids >= 0).all()
    assert (ids.sort(dim=-1).values.diff(dim=-1) != 0).all()


def test_a_seed_draws_the_same_ids():
    distribution = ExpertParallelTopkIdsDistribution(local_experts=16, global_experts=128)
    first, second = (
        distribution.sample((300, 4), DType.INT32, torch.Generator().manual_seed(7)) for _ in range(2)
    )
    assert first.equal(second)


@pytest.mark.parametrize(
    "values,inside",
    [
        ([[3, -1, -1, 0]], True),
        ([[-1, -1, -1, -1]], True),
        ([[3, 3, -1, -1]], False),
        ([[16, -1, -1, -1]], False),
        ([[-2, -1, -1, -1]], False),
    ],
    ids=["local_and_other", "all_other", "repeated", "past_the_rank", "below_minus_one"],
)
def test_contains_distinct_local_ids_and_any_number_of_minus_ones(values, inside):
    distribution = ExpertParallelTopkIdsDistribution(local_experts=16, global_experts=128)
    assert distribution.contains(torch.tensor(values, dtype=torch.int32), DType.INT32) is inside


def test_a_contract_names_it_by_its_kind():
    item = {"kind": "expert_parallel_topk_ids", "local_experts": 16, "global_experts": 128}
    assert semantics.contains(item, torch.tensor([[2, -1, -1, 15]], dtype=torch.int32), DType.INT32)
    assert not semantics.contains(item, torch.tensor([[2, 2, -1, 15]], dtype=torch.int32), DType.INT32)


def test_signed_integer_dtypes_only():
    distribution = ExpertParallelTopkIdsDistribution(local_experts=16, global_experts=128)
    assert distribution.accepts_dtype(DType.INT32) and distribution.accepts_dtype(DType.INT64)
    assert not any(distribution.accepts_dtype(d) for d in (DType.UINT8, DType.BOOL, DType.FLOAT32))


@pytest.mark.parametrize(
    "local,total,k,match",
    [(16, 100, 4, "do not split"), (2, 2, 4, "distinct routes")],
    ids=["uneven_ranks", "more_routes_than_experts"],
)
def test_rejects_experts_it_cannot_draw_from(local, total, k, match):
    distribution = ExpertParallelTopkIdsDistribution(local_experts=local, global_experts=total)
    with pytest.raises(ValueError, match=match):
        distribution.sample((4, k), DType.INT32, torch.Generator())

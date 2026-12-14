# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.op import OpContract
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.semantics import CuSeqlensDistribution, contains
from aklr.core.contract.spec import evaluated_json


def _drawn(distribution, parts, seed):
    generator = torch.Generator().manual_seed(seed)
    offsets = distribution.sample((parts + 1,), "int32", generator)
    return offsets, generator


@pytest.mark.parametrize("seed", range(8))
def test_a_draw_within_the_drawn_maximum_is_kept_exactly(seed):
    plain = CuSeqlensDistribution(min_seqlen=1, total=1000)
    plain_offsets, plain_generator = _drawn(plain, 6, seed)
    longest = int(plain_offsets.diff().max())
    for cap in (longest, 1000):
        drawn = CuSeqlensDistribution(min_seqlen=1, total=1000, draw_max_seqlen=cap)
        offsets, generator = _drawn(drawn, 6, seed)
        assert offsets.dtype == torch.int32
        assert torch.equal(offsets, plain_offsets)
        assert torch.equal(generator.get_state(), plain_generator.get_state())


@pytest.mark.parametrize("seed", range(16))
def test_two_sequences_over_the_cap_meet_at_the_nearest_valid_split(seed):
    plain = CuSeqlensDistribution(min_seqlen=1, total=10)
    first = int(_drawn(plain, 2, seed)[0][1])
    drawn = CuSeqlensDistribution(min_seqlen=1, total=10, draw_max_seqlen=6)
    lengths = _drawn(drawn, 2, seed)[0].diff().tolist()
    # 10 rows in two sequences of at most 6: the first holds 4 to 6, the nearest to its draw
    kept = min(max(first, 4), 6)
    assert lengths == [kept, 10 - kept]


@pytest.mark.parametrize(
    "parts,total,minimum,cap",
    [(8, 4096, 1, 700), (32, 131072 * 20, 1, 131072), (5, 50, 3, 11), (64, 10000, 16, 200)],
    ids=["eight", "qwen-context", "min-three", "min-sixteen"],
)
def test_an_over_cap_draw_moves_the_least_to_fit_the_cap(parts, total, minimum, cap):
    plain = CuSeqlensDistribution(min_seqlen=minimum, total=total)
    drawn = CuSeqlensDistribution(min_seqlen=minimum, total=total, draw_max_seqlen=cap)
    over_cap_draws = 0
    for seed in range(12):
        before = _drawn(plain, parts, seed)[0].diff().long()
        offsets = _drawn(drawn, parts, seed)[0]
        after = offsets.diff().long()
        over_cap_draws += int(before.max()) > cap
        assert drawn.contains(offsets, "int32")
        assert int(after.max()) <= cap and int(after.min()) >= minimum
        # what each sequence under the cap gains differs by at most one row, and the order is kept
        raised = after - before
        under_cap = after < cap
        if under_cap.any():
            assert int(raised[under_cap].max() - raised[under_cap].min()) <= 1
        assert bool((after[before > cap] == cap).all())
        shorter = before.unsqueeze(1) < before.unsqueeze(0)
        assert bool((after.unsqueeze(1) <= after.unsqueeze(0))[shorter].all())
    assert over_cap_draws


def test_a_cap_that_holds_exactly_the_rows_draws_every_sequence_at_it():
    drawn = CuSeqlensDistribution(min_seqlen=1, total=4 * 7, draw_max_seqlen=7)
    assert _drawn(drawn, 4, 0)[0].tolist() == [0, 7, 14, 21, 28]


@pytest.mark.parametrize("batch", [0, 3])
def test_every_row_of_a_batch_holds_the_one_drawn_partition(batch):
    drawn = CuSeqlensDistribution(min_seqlen=1, total=4 * 7, draw_max_seqlen=7)
    offsets = drawn.sample((batch, 5), "int32", torch.Generator().manual_seed(0))
    assert offsets.shape == (batch, 5) and offsets.dtype == torch.int32
    assert offsets.tolist() == [[0, 7, 14, 21, 28]] * batch


@pytest.mark.parametrize(
    "total,minimum,cap,message",
    [(29, 1, 7, "drawn"), (3, 1, 7, "rows hold no")],
    ids=["above-cap", "below-minimum"],
)
def test_rejects_a_partition_the_bounds_cannot_draw(total, minimum, cap, message):
    drawn = CuSeqlensDistribution(min_seqlen=minimum, total=total, draw_max_seqlen=cap)
    with pytest.raises(ValueError, match=message):
        drawn.sample((5,), "int32", torch.Generator())


def test_accepts_every_partition_of_the_whole_range():
    drawn = CuSeqlensDistribution(min_seqlen=1, total=10, draw_max_seqlen=4)
    assert drawn.contains(torch.tensor([0, 9, 10], dtype=torch.int32), "int32")
    assert not drawn.contains(torch.tensor([0, 10, 10], dtype=torch.int32), "int32")
    assert not drawn.contains(torch.tensor([0, 4, 9], dtype=torch.int32), "int32")


def test_the_drawn_maximum_is_an_expression_of_the_workload():
    drawn = CuSeqlensDistribution(min_seqlen=1, total="n_tokens", draw_max_seqlen="max_context // 2")
    evaluated = evaluated_json(drawn, {"n_tokens": 10, "max_context": 8})
    assert evaluated == {"kind": "cu_seqlens", "min_seqlen": 1, "total": 10, "draw_max_seqlen": 4}
    assert contains(evaluated, torch.tensor([0, 9, 10], dtype=torch.int32), "int32")


def test_without_a_drawn_maximum_the_json_holds_only_the_range():
    plain = CuSeqlensDistribution(min_seqlen=1, total="n_tokens")
    assert plain.model_dump(mode="json") == {"kind": "cu_seqlens", "min_seqlen": 1, "total": "n_tokens"}
    assert evaluated_json(plain, {"n_tokens": 10}) == {"kind": "cu_seqlens", "min_seqlen": 1, "total": 10}


@pytest.mark.parametrize(
    "bounds,message",
    [
        ({"min_seqlen": 1, "total": "n_kv_tokens", "draw_max_seqlen": "max_context"}, "unknown symbols"),
        ({"min_seqlen": 2, "total": 1}, "kv_indptr: cu_seqlens needs lo <= hi"),
        ({"min_seqlen": 2, "total": 1, "draw_max_seqlen": 4}, "kv_indptr: cu_seqlens needs lo <= hi"),
    ],
    ids=["drawn-maximum-out-of-scope", "minimum-above-total", "drawn-minimum-above-total"],
)
def test_a_contract_rejects_bounds_it_cannot_hold(bounds, message):
    contract = ContractRegistry.default().get("gated_attention_decode@1.0")
    kv_indptr = contract.inputs["kv_indptr"].model_copy(
        update={"distribution": ((None, CuSeqlensDistribution(**bounds)),)}
    )
    fields = {name: getattr(contract, name) for name in OpContract.model_fields}
    fields["inputs"] = {**contract.inputs, "kv_indptr": kv_indptr}
    with pytest.raises(ValueError, match=message):
        OpContract.model_validate(fields)

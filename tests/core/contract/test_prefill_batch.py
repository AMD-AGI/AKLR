# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, PrefillBatchDistribution


def draw(batch, tokens, context, dtype=DType.INT32):
    shapes = {"cu_seqlens": (batch + 1,), "seq_lens": (batch,), "prefix_lens": (batch,)}
    return {
        field: PrefillBatchDistribution(field=field, tokens=tokens, context=context).sample(
            shape, dtype, torch.Generator().manual_seed(3)
        )
        for field, shape in shapes.items()
    }


def test_prefill_batch_draws_a_long_context_chunk_then_new_prompts():
    """10 tokens over 3 requests in a 100-token context: 4, 3 and 3 new tokens, the first request's 96 before
    them cached."""
    drawn = draw(3, 10, 100)
    assert drawn["cu_seqlens"].tolist() == [0, 4, 7, 10]
    assert drawn["prefix_lens"].tolist() == [96, 0, 0]
    assert drawn["seq_lens"].tolist() == [100, 3, 3]


@pytest.mark.parametrize(
    ("batch", "tokens", "context"), [(1, 1, 1), (1, 991, 991), (18, 16384, 1014), (1, 16384, 81870)]
)
def test_prefill_batch_fields_agree_and_lie_in_the_domain(batch, tokens, context):
    drawn = draw(batch, tokens, context, DType.INT64)
    for field, values in drawn.items():
        distribution = PrefillBatchDistribution(field=field, tokens=tokens, context=context)
        assert values.dtype == torch.int64
        assert distribution.contains(values, DType.INT64)
    new = drawn["cu_seqlens"].diff()
    assert (drawn["seq_lens"] == drawn["prefix_lens"] + new).all()
    assert int(drawn["seq_lens"].max()) == context


def test_prefill_batch_accepts_any_batch_of_the_context():
    """The domain is every batch of sequences up to the context, not the drawn one."""
    cu = PrefillBatchDistribution(field="cu_seqlens", tokens=10, context=100)
    seq = PrefillBatchDistribution(field="seq_lens", tokens=10, context=100)
    prefix = PrefillBatchDistribution(field="prefix_lens", tokens=10, context=100)
    assert cu.contains(torch.tensor([0, 1, 9, 10], dtype=torch.int32), DType.INT32)
    assert not cu.contains(torch.tensor([0, 5, 5, 10], dtype=torch.int32), DType.INT32)
    assert not cu.contains(torch.tensor([0, 5, 9], dtype=torch.int32), DType.INT32)
    assert seq.contains(torch.tensor([1, 100], dtype=torch.int32), DType.INT32)
    assert not seq.contains(torch.tensor([101], dtype=torch.int32), DType.INT32)
    assert prefix.contains(torch.tensor([0, 99], dtype=torch.int32), DType.INT32)
    assert not prefix.contains(torch.tensor([100], dtype=torch.int32), DType.INT32)


def test_prefill_batch_needs_a_context_holding_each_request():
    with pytest.raises(ValueError, match="cannot hold"):
        draw(2, 10, 4)
    with pytest.raises(ValueError, match="cannot hold"):
        draw(3, 2, 100)

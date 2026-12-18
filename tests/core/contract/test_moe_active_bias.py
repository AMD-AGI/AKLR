# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import DType, MoeActiveBiasDistribution, contains

EXPERTS, TOPK = 128, 4


def draw(active, seed=0, dtype=DType.FLOAT32):
    return MoeActiveBiasDistribution(experts=EXPERTS, active=active).sample(
        (EXPERTS,), dtype, torch.Generator().manual_seed(seed)
    )


def routes(bias, rows, seed=1):
    """A sigmoid router's top-k of N(0, 1) logits with ``bias`` for the selection."""
    logits = torch.randn(rows, EXPERTS, generator=torch.Generator().manual_seed(seed))
    return (torch.sigmoid(logits) + bias.float()).topk(TOPK, dim=-1).indices


@pytest.mark.parametrize(("active", "rows"), [(108, 384), (40, 64), (TOPK, 16)])
def test_every_row_routes_within_the_active_experts_and_the_routes_read_them_all(active, rows):
    bias = draw(active)
    ids = routes(bias, rows)
    chosen = ids.unique()
    # the active experts are the ones without the large negative bias
    assert set(chosen.tolist()) == set((bias > -1).nonzero().flatten().tolist())
    assert chosen.numel() == active


def test_without_active_every_expert_is_in_play():
    bias = draw(0)
    assert (bias.abs() < 1 / 32).all()
    assert routes(bias, 384).unique().numel() == EXPERTS


def test_the_active_experts_are_the_generators_draw():
    assert not torch.equal(draw(108, seed=0), draw(108, seed=1))
    assert torch.equal(draw(108, seed=3), draw(108, seed=3))


def test_the_drawn_bias_is_in_the_domain_and_a_nan_is_not():
    bias = draw(108)
    assert contains({"kind": "moe_active_bias", "experts": EXPERTS, "active": 108}, bias, DType.FLOAT32)
    bias[0] = float("nan")
    assert not contains({"kind": "moe_active_bias", "experts": EXPERTS, "active": 108}, bias, DType.FLOAT32)
    assert draw(108, dtype=DType.BFLOAT16).dtype == torch.bfloat16
    assert not MoeActiveBiasDistribution(experts=EXPERTS).accepts_dtype(DType.INT32)


@pytest.mark.parametrize(("active", "shape"), [(129, (EXPERTS,)), (108, (EXPERTS + 1,))])
def test_an_active_count_past_the_experts_or_a_bias_of_another_width_is_refused(active, shape):
    with pytest.raises(ValueError, match="experts"):
        MoeActiveBiasDistribution(experts=EXPERTS, active=active).sample(
            shape, DType.FLOAT32, torch.Generator().manual_seed(0)
        )


@pytest.mark.parametrize(
    ("active", "accepted"), [(108, True), (0, True), (EXPERTS, True), (EXPERTS + 1, False)]
)
def test_a_contract_declaring_a_constant_active_count_is_checked_against_the_experts(active, accepted):
    from aklr.core.contract.op import OpContract
    from aklr.core.contract.spec import DTypeSpec, TensorSpec
    from aklr.plugins.vllm.models.minimax_m3.moe_wide.contract import MINIMAX_M3_MOE_WIDE as wide

    bias = TensorSpec(
        description="the bias",
        shape=("n_experts",),
        dtype=DTypeSpec(any_of=(DType.FLOAT32,)),
        distribution=MoeActiveBiasDistribution(experts=EXPERTS, active=active),
        lifetime="weight",
    )
    fields = {name: getattr(wide, name) for name in type(wide).model_fields}
    fields["inputs"] = {**wide.inputs, "correction_bias": bias}
    if accepted:
        OpContract(**fields)
    else:
        with pytest.raises(ValueError, match="needs lo <= hi"):
            OpContract(**fields)

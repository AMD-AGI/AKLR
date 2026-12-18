# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the Kimi-K3 routing contracts take: a correction bias of the model's size, and a kernel's routing where two
experts' ranking values are within the sigmoid's error of each other."""

import pytest
import torch

from aklr.core.contract import semantics
from tests.op_case import OpCase

EXPERTS = 896
BF16 = torch.bfloat16

K3_ROUTINGS = ("kimi_k3_moe_front_shared@1.0",)
K3_FUSED_FRONT = "kimi_k3_moe_fused_front@1.0"


def test_a_correction_bias_of_kimi_k3s_size_and_either_sign_is_the_contracts_and_validations():
    """Kimi-K3's correction biases are about 0.02 across, of both signs: the contract takes them, and validation
    draws its own that small, so that the sigmoids and the biases choose the experts together."""
    case = OpCase.of(K3_FUSED_FRONT)
    declared = case.contract.distributions_at(case.point)["correction_bias"]
    assert semantics.contains(declared, torch.tensor([-0.02, 0.0, 0.02]), "float32")
    drawn = case.inputs()["correction_bias"]
    assert drawn.min() < 0 < drawn.max() and drawn.abs().max() < 0.2


def k3_routing_call(logits, bias):
    """The reference's call of a Kimi-K3 routing contract on router ``logits`` [tokens, 896] and ``bias``: a
    front's, with the logits as its router columns between 8 gate, 8 up and 8 latent columns."""
    rows = logits.shape[0]
    return {
        "correction_bias": bias,
        "topk_ids": torch.zeros(rows, 16, dtype=torch.int32),
        "renormalize": True,
        "front": torch.cat([torch.ones(rows, 16), logits, torch.ones(rows, 8)], dim=1),
        "routed_input": torch.zeros(rows, 8, dtype=BF16),
        "shared_w2": torch.ones(16, 8, dtype=BF16),
    }


def k3_bias_ladder():
    """Biases from 2**-5 down by 2**-14 an expert: with logits of 0, so sigmoids of 0.5, the experts' ranking
    values step down alike from expert 0's, each a float32 exactly."""
    return (512 - torch.arange(EXPERTS)) * 2.0**-14


def k3_routing(contract_id, first, second, apart):
    """What the reference returns for two tokens on logits of 0 and ``k3_bias_ladder``, but for expert
    ``second``: its logit is 0.125 and its bias leaves its ranking value ``apart`` above expert ``first``'s
    (below it when ``apart`` is negative)."""
    logits, bias = torch.zeros(2, EXPERTS), k3_bias_ladder()
    logits[:, second] = 0.125
    bias[second] = (0.5 + bias[first] + apart) - torch.sigmoid(logits[0, second])
    reference = OpCase.of(contract_id).contract.reference
    return reference.reference(**k3_routing_call(logits, bias))


def k3_outputs(contract_id, returned):
    return {name: returned[name].clone() for name in OpCase.of(contract_id).contract.outputs}


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
@pytest.mark.parametrize(("first", "second"), [(2, 3), (15, 16)], ids=["order", "choice"])
@pytest.mark.parametrize(
    ("apart", "is_either"),
    [(2.0**-22, True), (2.0**-18, False)],
    ids=["four_ulps", "64_ulps"],
)
def test_two_experts_rank_either_way_only_within_the_sigmoids_error(
    contract_id, first, second, apart, is_either
):
    """A kernel's sigmoid is a few float32 ulps from the reference's, so where two experts' ranking values are
    that close it may rank them the other way, in the order of the 16 or as the last one chosen, with its own
    experts' weights; experts further apart rank as the reference's. The kernel here is the reference where
    the second expert is as far above the first as it is below it in the call."""
    case = OpCase.of(contract_id)
    expected = k3_routing(contract_id, first, second, -apart)
    kernel = k3_outputs(contract_id, k3_routing(contract_id, first, second, apart))
    assert expected["topk_ids"][0, first] == first and kernel["topk_ids"][0, first] == second
    assert case.contract.reference.check(k3_outputs(contract_id, expected), expected, case.schema()) == {}
    failed = case.contract.reference.check(kernel, expected, case.schema())
    assert (failed == {}) if is_either else ("topk_ids" in failed)


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
def test_experts_close_to_their_neighbours_but_not_to_each_other_keep_their_order(contract_id):
    """Expert 3 ranks 12 ulps below expert 2 and expert 4 as far below expert 3: a kernel may rank neighbours
    the other way, but expert 4 before expert 2 is past the sigmoid's error."""
    case = OpCase.of(contract_id)
    bias = k3_bias_ladder()
    bias[3], bias[4] = bias[2] - 12 * 2.0**-24, bias[2] - 24 * 2.0**-24
    reference = case.contract.reference
    expected = reference.reference(**k3_routing_call(torch.zeros(2, EXPERTS), bias))
    for order, is_allowed in (([3, 2, 4], True), ([2, 4, 3], True), ([4, 3, 2], False)):
        kernel = k3_outputs(contract_id, expected)
        kernel["topk_ids"][0, 2:5] = torch.tensor(order, dtype=torch.int32)
        failed = reference.check(kernel, expected, case.schema())
        assert (failed == {}) if is_allowed else ("topk_ids" in failed)


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
def test_a_kernel_that_ranks_two_close_experts_its_way_weighs_its_own_experts(contract_id):
    """The last expert chosen has another sigmoid than the one an ulp behind it: a kernel that chooses that one
    and returns the reference's weights of the other is wrong."""
    case = OpCase.of(contract_id)
    expected = k3_routing(contract_id, 15, 16, -(2.0**-24))
    kernel = k3_outputs(contract_id, k3_routing(contract_id, 15, 16, 2.0**-24))
    kernel["topk_weights"] = expected["topk_weights"].clone()
    assert list(case.contract.reference.check(kernel, expected, case.schema())) == ["topk_weights"]


@pytest.mark.parametrize("contract_id", K3_ROUTINGS)
def test_experts_of_one_logit_and_one_bias_rank_by_aiters_traversal_alone(contract_id):
    """All-zero logits and biases give every expert one ranking value in any kernel: aiter's traversal alone
    chooses, expert 252 first, and no slack lets a kernel choose or order them otherwise."""
    case = OpCase.of(contract_id)
    reference = case.contract.reference
    expected = reference.reference(**k3_routing_call(torch.zeros(2, EXPERTS), torch.zeros(EXPERTS)))
    assert expected["topk_ids"][0, 0] == 252
    assert reference.check(k3_outputs(contract_id, expected), expected, case.schema()) == {}
    for ids in (
        torch.arange(16, dtype=torch.int32).repeat(2, 1),  # the first 16 experts, of the same ranking value
        expected["topk_ids"].flip(-1),  # aiter's 16, out of its order
    ):
        other = k3_outputs(contract_id, expected)
        other["topk_ids"] = ids
        assert "topk_ids" in reference.check(other, expected, case.schema())


# the slack within which a fused front's float32 sums may rank two experts either way: 2**-13
K3_FRONT_SLACK = 2.0**-13


def k3_fused_call(bias):
    """A fused front's reference call on two tokens of zero hidden states, so router logits of exactly 0 in any
    kernel: the ranking values are the sigmoid's 0.5 plus ``bias``; 8 hidden, shared and latent columns."""
    return {
        "x": torch.zeros(2, 8, dtype=BF16),
        "front_weight": torch.ones(16 + EXPERTS + 8, 8, dtype=BF16),
        "correction_bias": bias,
        "shared_w2": torch.ones(8, 8, dtype=BF16),
        "routed_input": torch.zeros(2, 8, dtype=BF16),
        "topk_ids": torch.zeros(2, 16, dtype=torch.int32),
        "renormalize": True,
    }


def test_a_fused_front_s_slot_ranks_against_every_earlier_one_not_only_its_neighbour():
    """Experts 0..15 ranked ascending, each K3_FRONT_SLACK / 2 above the one before: every neighbour is within the
    slack, but the last ranks 7.5 times the slack above the first, so that order fails."""
    case = OpCase.of(K3_FUSED_FRONT)
    reference = case.contract.reference
    bias = torch.full((EXPERTS,), -0.25)
    bias[:16] = 0.01 + torch.arange(16) * (K3_FRONT_SLACK / 2)
    expected = reference.reference(**k3_fused_call(bias))
    kernel = k3_outputs(K3_FUSED_FRONT, expected)
    kernel["topk_ids"][:] = torch.arange(16, dtype=torch.int32)
    assert "topk_ids" in reference.check(kernel, expected, case.schema())

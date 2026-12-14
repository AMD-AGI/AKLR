# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""fp8_moe_experts_ep@1.0's domain: GLM-5.3-Flash's experts on a rank of EP4 are a scenario of it."""

import pytest
import torch

from aklr.plugins.sglang.layers.moe_fp8_experts.contract import FP8_MOE_EXPERTS_EP
from tests.op_case import OpCase
from tests.plugins.sglang.cases import SMALL_POINTS

(SMALL,) = (p for p in SMALL_POINTS if p.contract_id == "fp8_moe_experts_ep@1.0")
# sglang 0.5.23 at TP4 + EP4: 72 of the 288 experts on a rank, top 8, hidden 4096, intermediate 2048
FLASH = {"n_tokens": 8, "model_dim": 4096, "inter_dim": 2048, "n_experts": 72, "topk": 8}


def flash(axes=None, attrs=None, dtypes=None):
    """GLM-5.3-Flash's Point with ``axes``, ``attrs`` and ``dtypes`` changed."""
    return SMALL.model_copy(
        update={
            "axes": FLASH | (axes or {}),
            "attrs": {"ep_size": 4} | (attrs or {}),
            "dtypes": SMALL.dtypes | (dtypes or {}),
        }
    )


@pytest.mark.parametrize("n_tokens", [1, 576, 8192], ids=["decode", "widest_graph", "prefill"])
def test_takes_glm_5_3_flash_s_experts_on_a_rank(n_tokens):
    assert FP8_MOE_EXPERTS_EP.domain.contains(flash(axes={"n_tokens": n_tokens}))


def test_the_group_s_experts_are_the_ranks_times_a_rank_s():
    """288 experts: a token's top 8 fit them, though a rank holds 72; one rank of 4 holding 4 experts
    leaves 16, which a top 17 does not fit."""
    assert FP8_MOE_EXPERTS_EP.domain.contains(flash(axes={"n_experts": 4, "topk": 16}))
    assert not FP8_MOE_EXPERTS_EP.domain.contains(flash(axes={"n_experts": 4, "topk": 17}))


@pytest.mark.parametrize(
    "changed",
    [
        {"axes": {"model_dim": 4000}},
        {"axes": {"inter_dim": 2000}},
        {"dtypes": {"hidden_states": "float16"}},
        {"dtypes": {"w1": "bfloat16", "w2": "bfloat16"}},
        {"dtypes": {"topk_ids": "int64"}},
    ],
    ids=["hidden_not_128s", "intermediate_not_128s", "fp16_tokens", "bf16_experts", "int64_ids"],
)
def test_leaves_what_the_fp8_block_scheme_does_not_cover(changed):
    assert not FP8_MOE_EXPERTS_EP.domain.contains(flash(**changed))


def test_a_batch_padded_to_a_captured_size_names_expert_0_in_every_slot_of_a_padding_row():
    """sglang fills the rows past a graph's real tokens with id 0 (and weight 0): 40 such rows are
    320 routes to one expert, more than any count of distinct rows."""
    (_, ids), *_ = OpCase.of("fp8_moe_experts_ep@1.0").schema().inputs["topk_ids"].distribution
    routed = torch.tensor([[3, 0, 15, 7, 9, 1, 12, 4]] * 8, dtype=torch.int32)
    padding = torch.zeros((40, 8), dtype=torch.int32)
    assert ids.contains(torch.cat([routed, padding]), "int32")
    drawn = ids.sample((48, 8), "int32", torch.Generator().manual_seed(0))
    assert bool((drawn[-12:] == 0).all())
    (_, weights), *_ = OpCase.of("fp8_moe_experts_ep@1.0").schema().inputs["topk_weights"].distribution
    assert weights.contains(torch.cat([torch.full((8, 8), 0.3125), torch.zeros((40, 8))]), "float32")
    drawn = weights.sample((48, 8), "float32", torch.Generator().manual_seed(0))
    assert bool((drawn[-12:] == 0).all())
    assert bool((drawn[:36] > 0).all())


def test_a_kernel_gets_the_routing_the_experts_the_clamp_and_the_rank_s_first_expert():
    assert list(OpCase.of("fp8_moe_experts_ep@1.0").schema().kernel_call_keys) == [
        "hidden_states",
        "topk_weights",
        "topk_ids",
        "w1",
        "w1_scale",
        "w2",
        "w2_scale",
        "ep_size",
        "swiglu_limit",
        "expert_offset",
        "out_dtype",
        "out",
    ]

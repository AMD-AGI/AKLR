# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a Qwen2-MoE contract derived from another one declares."""

import pytest

from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec


def test_the_prefill_op_answers_for_its_own_token_axis():
    """The prefill op is the verify op with another n_tokens axis. What it derives from its axes follows that
    axis (any size of a prefill chunk), not the verify op's (every count from 1, each matched exactly)."""
    registry = ContractRegistry.default()
    verify = registry.get("qwen2_moe_mxfp4_router_experts@1.0")
    prefill = registry.get("qwen2_moe_mxfp4_router_experts_prefill@1.0")
    tokens = prefill.var_axes["n_tokens"]
    assert tokens == prefill.axes["n_tokens"] != verify.axes["n_tokens"]
    assert tokens.any_size and not verify.var_axes["n_tokens"].any_size


@pytest.mark.parametrize(
    "contract_id", ["qwen2_moe_mxfp4_router_experts@1.0", "qwen2_moe_mxfp4_router_experts_prefill@1.0"]
)
@pytest.mark.parametrize(
    ("inter_dim", "intermediate_pad"), [(768, 128), (640, 0)], ids=["padded_to_768", "unpadded_640"]
)
def test_the_mxfp4_ops_take_qwen38s_experts_padded_or_not(contract_id, inter_dim, intermediate_pad):
    """Qwen3.8-Flash-Next's experts at TP1 (intermediate size 640) as sglang holds them for aiter: padded to 768,
    or kept at 640 (SGLANG_AITER_K3_OPT=1), where the shuffled e8m0 scales of w2 pad its 20 columns of blocks to 24.
    """
    point = PointSpec(
        contract_id=contract_id,
        axes={"n_tokens": 4096, "model_dim": 2560, "n_routed": 512, "inter_dim": inter_dim},
        dtypes={
            **dict.fromkeys(("hidden_states", "router_weight", "shared_gate_weight", "out"), "bfloat16"),
            **dict.fromkeys(("w1", "w2"), "float4_e2m1"),
            **dict.fromkeys(("w1_scale", "w2_scale"), "float8_e8m0"),
        },
        attrs={"topk": 10, "intermediate_pad": intermediate_pad},
        layout_variant_name="shuffled_16x16",
    )
    assert ContractRegistry.default().get(contract_id).domain.contains(point)

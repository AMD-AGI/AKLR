# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a Qwen2-MoE contract derived from another one declares."""

from aklr.core.contract.registry import ContractRegistry


def test_the_prefill_op_answers_for_its_own_token_axis():
    """The prefill op is the verify op with another n_tokens axis. What it derives from its axes follows that
    axis (any size of a prefill chunk), not the verify op's (every count from 1, each matched exactly)."""
    registry = ContractRegistry.default()
    verify = registry.get("qwen2_moe_mxfp4_router_experts@1.0")
    prefill = registry.get("qwen2_moe_mxfp4_router_experts_prefill@1.0")
    tokens = prefill.var_axes["n_tokens"]
    assert tokens == prefill.axes["n_tokens"] != verify.axes["n_tokens"]
    assert tokens.any_size and not verify.var_axes["n_tokens"].any_size

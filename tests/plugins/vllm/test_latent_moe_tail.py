# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract of Kimi-K3's latent-MoE tail on vLLM (kimi_k3_latent_moe_tail) states."""

from aklr.plugins.vllm.models.kimi_k3.latent_moe.contract import KIMI_K3_LATENT_MOE_TAIL


def test_the_contract_states_vllms_write_into_the_shared_partial():
    """vLLM's tail adds the up-projection into its shared output in place; the op says so, so that vLLM's tail is
    its baseline as vLLM calls it."""
    assert KIMI_K3_LATENT_MOE_TAIL.mutable_inputs == ("shared",)


def test_the_contract_states_the_ops_rows():
    """The tail has no row limit of its own: vLLM runs it on every step, a prefill chunk's thousands of tokens too."""
    rows = KIMI_K3_LATENT_MOE_TAIL.axes["n_tokens"]
    assert rows.lo == 1 and rows.hi >= 8192

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the gated hyper-connection prefill contracts declare for their token axis."""

import pytest

from aklr.core.contract.registry import ContractRegistry

PREFILL = {
    "hc_mix_prefill@1.0": 2048,
    "hc_combine_norm_prefill@1.0": 257,
    "hc_mix_inject_prefill@1.0": 257,
    "hc_combine_norm_logits_prefill@1.0": 257,
}


@pytest.mark.parametrize("contract_id", sorted(PREFILL))
def test_a_prefill_op_answers_for_its_own_token_axis(contract_id):
    """A prefill op derived from a decode op declares another n_tokens axis. What it derives from its axes follows
    that axis (any size of a prefill chunk), not the decode op's (every count from 1, each matched exactly)."""
    registry = ContractRegistry.default()
    contract = registry.get(contract_id)
    tokens = contract.var_axes["n_tokens"]
    assert tokens == contract.axes["n_tokens"] and tokens.any_size
    assert (tokens.lo, tokens.hi) == (PREFILL[contract_id], 16384)
    assert not registry.get("hc_mix@1.0").var_axes["n_tokens"].any_size

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from tests.op_case import OpCase

GATED_ATTENTION = [
    "gated_attention_decode@1.0",
    "gated_attention_decode_group_fp8_quant@1.0",
    "gated_attention_prefill@1.0",
    "gated_attention_prefill_group_fp8_quant@1.0",
]


@pytest.mark.parametrize("contract_id", GATED_ATTENTION)
def test_positions_stay_two_rows_inside_the_cos_sin_table(contract_id: str) -> None:
    """sglang serves positions up to the table's rows - 3 (a request holds at most context_len - 2
    tokens), and its fused mRoPE reads 160 floats past a temporal position's row: every drawn
    position leaves those two rows inside the table."""
    case = OpCase.of(contract_id)
    for seed in range(8):
        args = case.inputs(f"numeric/{seed}")
        assert int(args["positions"].max()) <= args["cos_sin_cache"].shape[0] - 3


def test_gdn_decode_sliced_takes_qwen3_5_35b_on_one_rank() -> None:
    """Qwen3.5-35B-A3B unsharded (an RL rollout engine at TP1): 16 key heads and 32 value heads of
    128, so conv_dim = 2 * 16 * 128 + 32 * 128, on the 1120 state slots of 128 running requests."""
    case = OpCase.of("gdn_decode_sliced@1.0")
    axes = {
        "n_tokens": 32,
        "n_slots": 1120,
        "n_v_heads": 32,
        "key_dim": 128,
        "value_dim": 128,
        "conv_dim": 8192,
    }
    assert case.contract.domain.contains(case.point.model_copy(update={"axes": axes}))


def test_gdn_decode_sliced_draws_projections_whose_rows_lie_apart() -> None:
    """Its strided layout: rows of a wider buffer, as the column slices of a packed projection."""
    case = OpCase.of("gdn_decode_sliced@1.0")
    call = case.call(case.inputs())
    for name in ("projected_qkvz", "projected_ba"):
        assert call[name].stride(0) > call[name].shape[1] and not call[name].is_contiguous()

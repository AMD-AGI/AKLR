# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from tests.op_case import OpCase

GATED_ATTENTION = [
    "gated_attention_decode@1.0",
    "gated_attention_decode_bf16_cache@1.0",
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

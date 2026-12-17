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


@pytest.mark.parametrize("rows", [1, 128])
def test_gated_attention_decode_bf16_cache_takes_qwen3_5_35b_on_one_rank(rows: int) -> None:
    """Qwen3.5-35B-A3B unsharded with BF16 KV pools (an RL rollout engine at TP1, --kv-cache-dtype
    auto): 16 query heads with their gates and 2 KV heads of 256, and the engine's pool of
    max_total_num_tokens 3914526 slots and the padding slot, 4.0 GB a pool: past 2**31 bytes."""
    case = OpCase.of("gated_attention_decode_bf16_cache@1.0")
    slots = 3914526 + 1
    assert slots * 2 * 256 * 2 > 2**31
    axes = {
        "n_tokens": rows,
        "qkv_dim": 16 * 2 * 256 + 2 * 2 * 256,
        "n_kv_heads": 2,
        "head_dim": 256,
        "n_slots": slots,
        "n_positions": 262144,
        "n_offsets": rows + 1,
        "n_kv_tokens": 4096 * rows,
    }
    point = case.point.model_copy(update={"axes": axes})
    assert case.contract.domain.contains(point)


@pytest.mark.parametrize(
    ("contract_id", "pool"),
    [("gated_attention_decode_bf16_cache@1.0", "float8_e4m3fn"), ("gated_attention_decode@1.0", "bfloat16")],
    ids=["bf16_cache_op_on_fp8_pools", "fp8_cache_op_on_bf16_pools"],
)
def test_a_gated_attention_decode_takes_the_pools_of_its_own_dtype_only(contract_id: str, pool: str) -> None:
    """The BF16-pool decode and the FP8-pool decode each decline the other's pools: the route picks
    between them by the engine's KV cache dtype."""
    case = OpCase.of(contract_id)
    dtypes = {**case.point.dtypes, "key_cache": pool, "value_cache": pool}
    assert not case.contract.domain.contains(case.point.model_copy(update={"dtypes": dtypes}))


def test_gated_attention_decode_bf16_cache_draws_rows_shorter_than_a_graph_s_buffer() -> None:
    """A decode graph hands kv_indices as its buffer, max_running_requests x context_len entries (a rollout
    engine's holds 33554560), of which kv_indptr addresses the requests' own slots: in a buffer past 4096
    entries a row, the drawn rows attend 4096 slots on average and the entries after them go unread."""
    point = OpCase.of("gated_attention_decode_bf16_cache@1.0").point
    axes = {**point.axes, "n_tokens": 2, "n_offsets": 3, "n_kv_tokens": 20000}
    args = OpCase(point.model_copy(update={"axes": axes})).inputs()
    assert args["kv_indices"].shape == (20000,)
    assert args["kv_indptr"].tolist()[0] == 0 and args["kv_indptr"].tolist()[-1] == 2 * 4096

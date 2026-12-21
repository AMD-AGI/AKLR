# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract import semantics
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


BF16_CACHE = "gated_attention_decode_bf16_cache@1.0"


def _bf16_cache_case(rows: int = 2, buffer: int = 20000, max_kv_len: int = 4096) -> OpCase:
    point = OpCase.of(BF16_CACHE).point
    axes = {**point.axes, "n_tokens": rows, "n_offsets": rows + 1, "n_kv_tokens": buffer}
    return OpCase(point.model_copy(update={"axes": axes, "attrs": {"max_kv_len": max_kv_len}}))


@pytest.mark.parametrize(
    ("max_kv_len", "drawn"), [(4096, 3072), (32768, 6144), (262144, 6144)], ids=["p16", "p128", "pmax"]
)
def test_gated_attention_decode_bf16_cache_draws_rows_shorter_than_a_graph_s_buffer(
    max_kv_len: int, drawn: int
) -> None:
    """A decode graph hands kv_indices as its buffer, max_running_requests x context_len entries (a rollout
    engine's holds 33554560), of which kv_indptr addresses the requests' own slots: the drawn rows attend a
    rollout's lengths in the graph's bucket (3072 slots a row on average in the one of 4096, 6144 past
    it), no row more than the bucket holds, and the entries after them go unread."""
    case = _bf16_cache_case(rows=8, buffer=33554560, max_kv_len=max_kv_len)
    distribution = case.schema().distributions_at(case.point)["kv_indptr"]
    assert distribution["kind"] == "prefix_cu_seqlens"
    offsets = semantics.PrefixCuSeqlensDistribution.model_validate(distribution).sample(
        (9,), "int32", torch.Generator().manual_seed(0)
    )
    lengths = offsets.diff().tolist()
    assert offsets[0] == 0 and offsets[-1] == 8 * drawn
    assert max(lengths) <= max_kv_len and len(set(lengths)) > 1


def test_gated_attention_decode_bf16_cache_draws_the_rows_a_short_buffer_holds() -> None:
    """In a buffer shorter than the drawn lengths the rows fill it."""
    args = _bf16_cache_case(rows=2, buffer=4000).inputs()
    assert args["kv_indices"].shape == (4000,)
    assert args["kv_indptr"].tolist()[0] == 0 and args["kv_indptr"].tolist()[-1] == 4000


@pytest.mark.parametrize(
    ("max_kv_len", "offsets", "contained"),
    [
        (4096, [0, 3000], True),
        (32768, [0, 8192], True),
        (32768, [0, 4096], True),
        (4096, [0, 8192], False),
    ],
    ids=["shorter", "longer", "the_bucket_below", "past_the_graph_s_longest"],
)
def test_gated_attention_decode_bf16_cache_takes_any_rows_within_the_buffer(
    max_kv_len: int, offsets: list[int], contained: bool
) -> None:
    """The route forwards a one-row graph's 33554560-entry buffer with whatever length the request holds:
    kv_indptr's last offset lies anywhere within it, each row within the graph's longest request."""
    case = _bf16_cache_case(rows=1, buffer=33554560, max_kv_len=max_kv_len)
    distribution = case.schema().distributions_at(case.point)["kv_indptr"]
    assert semantics.contains(distribution, torch.tensor(offsets, dtype=torch.int32), "int32") is contained


def test_gated_attention_decode_bf16_cache_takes_no_offsets_past_the_buffer() -> None:
    """Rows within the graph's longest request whose last offset passes kv_indices' length."""
    case = _bf16_cache_case(rows=2, buffer=3000, max_kv_len=4096)
    distribution = case.schema().distributions_at(case.point)["kv_indptr"]
    assert semantics.contains(distribution, torch.tensor([0, 1500, 3000], dtype=torch.int32), "int32")
    assert not semantics.contains(distribution, torch.tensor([0, 1500, 3001], dtype=torch.int32), "int32")


def test_gated_attention_decode_bf16_cache_takes_a_graph_s_padding_rows() -> None:
    """Five requests in an eight-row decode graph: sglang gives its three padding rows slot 0, and the
    drawn batches hold such rows too."""
    case = _bf16_cache_case(rows=8, buffer=4096)
    distribution = case.schema().distributions_at(case.point)["cache_locations"]
    slots = torch.tensor([17, 5, 301, 44, 9, 0, 0, 0])
    assert semantics.contains(distribution, slots, "int64")
    assert not semantics.contains(distribution, torch.tensor([17, 5, 301, 44, 9, 5, 0, 0]), "int64")
    padded = [int((case.inputs(f"numeric/{seed}")["cache_locations"] == 0).sum()) for seed in range(24)]
    assert 0 in padded and max(padded) > 1


def _padded_call(contract_id: str) -> tuple[dict, dict]:
    """A drawn call of four rows whose last two are at slot 0, and the reference's outputs on it."""
    case = OpCase.of(contract_id)
    args = case.inputs()
    args["cache_locations"] = torch.tensor([7, 3, 0, 0])
    # a pool that holds something at slot 0, which the first row attends
    for pool in ("key_cache", "value_cache"):
        args[pool] = args[pool].clone()
        args[pool][0] = torch.linspace(-1, 1, args[pool][0].numel()).reshape(args[pool][0].shape)
    args["kv_indices"] = args["kv_indices"].clone()
    args["kv_indices"][0] = 0
    return args, case.contract.reference.reference(**args, **case.point.attrs)


def test_gated_attention_decode_bf16_cache_writes_no_padding_row() -> None:
    """A row at slot 0 is a padding row and writes nothing, as sglang's store skips that slot: both
    pools keep slot 0, which a row may attend as any other, and the other rows write theirs."""
    args, outputs = _padded_call(BF16_CACHE)
    for pool in ("key_cache", "value_cache"):
        assert torch.equal(outputs[pool][0], args[pool][0])
        assert not torch.equal(outputs[pool][[7, 3]], args[pool][[7, 3]])
        untouched = [s for s in range(args[pool].shape[0]) if s not in (7, 3)]
        assert torch.equal(outputs[pool][untouched], args[pool][untouched])
    width = args["projected_qkv"].shape[1] - 2 * 2 * 256
    values = args["projected_qkv"][:, width + 2 * 256 :].reshape(4, 2, 256)
    assert torch.equal(outputs["value_cache"][[7, 3]], values[:2])
    assert outputs["gated"].shape == (4, width // 2) and bool(outputs["gated"].isfinite().all())


def test_the_fp8_pool_decode_writes_slot_0_as_any_slot() -> None:
    """The FP8-pool ops have no padding slot: sglang's fused FP8 write stores every row."""
    args, outputs = _padded_call("gated_attention_decode@1.0")
    assert not torch.equal(outputs["value_cache"][0].float(), args["value_cache"][0].float())


@pytest.mark.parametrize(
    ("max_kv_len", "contained"),
    [(4096, True), (32768, True), (131072, True), (262144, True), (8192, False), (524288, False)],
)
def test_gated_attention_decode_bf16_cache_takes_the_longest_requests_of_sglang_s_decode_graphs(
    max_kv_len: int, contained: bool
) -> None:
    """sglang launches a partition per 256 tokens of the longest request its decode graph serves: the
    graphs of requests up to 4096 and up to 32768 tokens, then the context's (131072 or 262144 here)."""
    point = OpCase.of(BF16_CACHE).point.model_copy(update={"attrs": {"max_kv_len": max_kv_len}})
    assert OpCase.of(BF16_CACHE).contract.domain.contains(point) is contained

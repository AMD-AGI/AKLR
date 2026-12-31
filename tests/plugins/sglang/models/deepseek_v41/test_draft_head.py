# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""deepseek_v41_draft_head@1.0: DeepSeek-V4.1-Flash's DSpark draft graph head contract and bitwise output check."""

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.contract.spec import DeterminismLevel
from aklr.plugins.sglang.models.deepseek_v41.contract import DEEPSEEK_V41_DRAFT_HEAD
from tests.op_case import OpCase
from tests.plugins.sglang.cases import SMALL_POINTS

CONTRACT_ID = "deepseek_v41_draft_head@1.0"
OUTPUT_NAMES = ("row_values", "swa_page_indices", "page_table", "streams")


def served_point(n_requests: int = 1, rows_per_request: int = 5, dtypes: dict[str, str | None] | None = None):
    small = next(p for p in SMALL_POINTS if p.contract_id == CONTRACT_ID)
    n_tokens = n_requests * rows_per_request
    return small.model_copy(
        update={
            "axes": {
                "n_requests": n_requests,
                "n_tokens": n_tokens,
                "n_req_slots": 129,
                "max_context": 1048586,
                "n_full_slots": 1048832,
                "n_pages": 4097,
                "vocab": 129280,
                "row_stride": ((n_tokens + 3) // 4) * 4,
            },
            "attrs": {"rows_per_request": rows_per_request},
            "dtypes": small.dtypes | (dtypes or {}),
        }
    )


@pytest.mark.parametrize("n_requests", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "dtypes",
    [
        {},
        {"seq_lens": "int32", "req_pool_indices": "int32", "out_cache_loc": "int64", "input_ids": "int32"},
    ],
    ids=["sglang_default", "alt_int_dtypes"],
)
def test_domain_takes_served_draft_head_points(n_requests, dtypes):
    assert DEEPSEEK_V41_DRAFT_HEAD.domain.contains(served_point(n_requests=n_requests, dtypes=dtypes))
    assert DEEPSEEK_V41_DRAFT_HEAD.compare.determinism == DeterminismLevel.BITWISE


@pytest.mark.parametrize(
    "bad_update",
    [
        {"axes": {"n_requests": 2, "n_tokens": 5}},
        {"axes": {"row_stride": 12}},
        {"axes": {"max_context": 600, "n_pages": 2}},
        {"dtypes": {"embedding": "float16"}},
        {"dtypes": {"streams": "float32"}},
    ],
    ids=["mismatched_rows", "wrong_row_stride", "wrong_pages", "fp16_embedding", "fp32_streams"],
)
def test_domain_rejects_out_of_contract_points(bad_update):
    small = next(p for p in SMALL_POINTS if p.contract_id == CONTRACT_ID)
    merged = {
        "axes": small.axes | bad_update.get("axes", {}),
        "dtypes": small.dtypes | bad_update.get("dtypes", {}),
    }
    assert not DEEPSEEK_V41_DRAFT_HEAD.domain.contains(small.model_copy(update=merged))


def test_dispatch_key_and_kernel_call_keys():
    assert callable(FastKeyFnGenerator(FastKeyCodec.from_contract(DEEPSEEK_V41_DRAFT_HEAD), None).generate())
    assert list(OpCase.of(CONTRACT_ID).schema().kernel_call_keys) == [
        "seq_lens",
        "req_pool_indices",
        "out_cache_loc",
        "req_to_token",
        "full_to_swa",
        "input_ids",
        "embedding",
        "row_values",
        "page_table",
        "rows_per_request",
        "swa_page_indices",
        "streams",
    ]


@pytest.mark.parametrize("n_requests", [1, 2], ids=["padded_5_to_8", "aligned_10_to_12"])
def test_outputs_have_16_byte_aligned_row_values_and_zero_tail_and_four_streams(n_requests):
    small = next(p for p in SMALL_POINTS if p.contract_id == CONTRACT_ID)
    n_tokens = n_requests * 5
    row_stride = ((n_tokens + 3) // 4) * 4
    point = small.model_copy(
        update={
            "axes": small.axes | {"n_requests": n_requests, "n_tokens": n_tokens, "row_stride": row_stride}
        }
    )
    case = OpCase(point)
    call = case.inputs() | {"rows_per_request": 5}
    expected = case.contract.reference.reference(**call)

    assert expected["row_values"].shape == (4, row_stride)
    assert (expected["row_values"].stride(0) * expected["row_values"].element_size()) % 16 == 0
    assert torch.count_nonzero(expected["row_values"][:, n_tokens:]) == 0
    assert expected["swa_page_indices"].shape == (n_tokens, 192)
    assert expected["page_table"].shape == (n_tokens, small.axes["n_pages"])
    assert expected["streams"].shape == (n_tokens, 4, 5120)
    assert expected["streams"].dtype == torch.bfloat16
    looked_up = call["embedding"][call["input_ids"].long()]
    for s in range(4):
        assert torch.equal(expected["streams"][:, s], looked_up)


@pytest.mark.parametrize("mutated_name", OUTPUT_NAMES)
def test_bitwise_check_catches_mutation_of_every_output(mutated_name):
    case = OpCase.of(CONTRACT_ID)
    schema = case.schema()
    call = case.inputs() | {"rows_per_request": 5}
    expected = case.contract.reference.reference(**call)
    clean = {name: expected[name].clone() for name in OUTPUT_NAMES}
    assert case.contract.reference.check(clean, expected, schema) == {}

    corrupted = {name: expected[name].clone() for name in OUTPUT_NAMES}
    target = corrupted[mutated_name]
    if target.dtype == torch.bfloat16:
        bits = target.view(torch.int16)
        bits.reshape(-1)[0] ^= 1
    else:
        # Also exercise mutating the padded tail of row_values as well as live entries
        target.reshape(-1)[-1] ^= 1
    failures = case.contract.reference.check(corrupted, expected, schema)
    assert list(failures) == [mutated_name]

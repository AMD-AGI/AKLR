# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""DeepSeek-V4.1-Flash monokernel contracts: the verify head's hash inputs and the Engram wkv's ranks."""

import pytest
import torch

from tests.op_case import OpCase

_HEAD = "deepseek_v41_flash_verify_head@1.0"


def test_verify_head_a_history_with_fewer_slots_than_requests_is_outside_the_domain() -> None:
    """Each request reads its own history row: the slots must hold every request."""
    point = OpCase.of(_HEAD).point
    with pytest.raises(ValueError, match="outside the domain"):
        OpCase(point.model_copy(update={"axes": {**point.axes, "n_slots": point.axes["n_requests"] - 1}}))


def test_verify_head_a_compressed_id_times_a_multiplier_fits_int64() -> None:
    """The hash's products never wrap: SGLang's hash buckets non-negative rolling XORs."""
    case = OpCase.of(_HEAD)
    spec = case.contract.inputs
    worst = spec["token_map"].distribution[0][1].hi * spec["multipliers"].distribution[0][1].hi
    assert worst < 2**63
    inputs = case.inputs()
    products = inputs["token_map"].max() * inputs["multipliers"]
    assert bool((products >= 0).all())


def test_verify_head_draws_history_and_slots_its_rows_read() -> None:
    """Each request its own slot, every history id and row id within the vocabulary the token map covers."""
    case = OpCase.of(_HEAD)
    inputs, vocab = case.inputs(), case.point.axes["vocab"]
    slots = inputs["req_slots"]
    assert slots.unique().numel() == slots.numel() and int(slots.max()) < case.point.axes["n_slots"]
    for name in ("input_ids", "history"):
        assert 0 <= int(inputs[name].min()) and int(inputs[name].max()) < vocab


def test_engram_kv_every_rank_draws_the_same_rows_and_its_own_weight() -> None:
    """The staged rows are the group's after the all-reduce; each rank holds its own slice of wkv."""
    case = OpCase.of("deepseek_v41_flash_engram_kv@1.0")
    first, second = case.inputs(rank=0), case.inputs(rank=1)
    assert torch.equal(first["x"], second["x"])
    assert not torch.equal(first["w"].view(torch.uint8), second["w"].view(torch.uint8))
    assert first["w"].shape == (2 * 25600 // case.point.attrs["tp_size"], 6144)

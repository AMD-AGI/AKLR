# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's layer contract: the sizes of the caches and the slot table a server passes, and the check of
the next layer's caches."""

import pytest
import torch

from tests.op_case import OpCase

_CACHED = {"next_k_cache": "next_k", "next_v_cache": "next_v"}


def _step(n_next_slots: int, sqnr_db: float = 22.0):
    """A launch's outputs the contract allows, at ``n_next_slots`` rows a cache: next_k and next_v at ``sqnr_db``
    against the reference (the contract bounds them at 18 dB), the caches left as they came but for the step's
    rows, which hold those next_k and next_v in fp8. Returns the check, its arguments and the rows written."""
    point = OpCase.of("muse_spark_layer@1.0").point
    case = OpCase(point.model_copy(update={"axes": {**point.axes, "n_next_slots": n_next_slots}}))
    call = case.call(case.inputs())
    expected = case.contract.reference.reference([call], 0)
    generator = torch.Generator().manual_seed(0)
    outputs = {}
    for name in ("next_input", "q", "o_gate", "residual"):
        outputs[name] = expected[name].to(
            call[name].dtype if name in case.contract.inputs else torch.bfloat16
        )
    rows = call["swa_map"][call["slots"]] if call["next_sliding"] else call["slots"]
    for cache, name in _CACHED.items():
        exact = expected[name].float()
        noise = torch.randn(exact.shape, generator=generator)
        noise *= exact.norm() / noise.norm() * 10 ** (-sqnr_db / 20)
        outputs[name] = (exact + noise).to(torch.bfloat16)
        outputs[cache] = call[cache].clone()
        outputs[cache][rows] = outputs[name].float().clamp(-448, 448).to(torch.float8_e4m3fn)
    return case.contract.reference.check, outputs, expected, case.schema(), rows


def test_muse_spark_caches_holding_the_rows_the_launch_returns_pass_with_them() -> None:
    """The step's rows of the next layer's caches are next_k and next_v in fp8: with those within their bound,
    their copies are too."""
    check, outputs, expected, schema, _ = _step(256)
    assert check(outputs, expected, schema) == {}


@pytest.mark.parametrize("n_next_slots", [256, 16384])
@pytest.mark.parametrize("cache", list(_CACHED))
@pytest.mark.parametrize("where", ["a row the step writes", "a row the step leaves"])
def test_muse_spark_one_wrong_value_of_a_cache_is_rejected_whatever_the_cache_s_size(
    where: str, cache: str, n_next_slots: int
) -> None:
    """A written row holds the launch's own next_k or next_v, and every other row what it held before the call:
    one value off either is the cache's failure, in a cache of any size."""
    check, outputs, expected, schema, rows = _step(n_next_slots)
    written = set(rows.tolist())
    row = (
        rows[0].item()
        if where == "a row the step writes"
        else next(r for r in range(256) if r not in written)
    )
    outputs[cache].view(torch.uint8)[row, 0, 0] ^= 0x40
    assert set(check(outputs, expected, schema)) == {cache}


def test_muse_spark_next_layer_s_caches_and_slot_table_take_sizes_of_their_own() -> None:
    """SGLang keeps the full and the sliding layers' caches in pools of different sizes, and its slot table
    has a row a slot of the full pool and one more: a call passes three sizes, and the rows the launch
    writes are in the next layer's caches."""
    point = OpCase.of("muse_spark_layer@1.0").point
    axes = {**point.axes, "n_next_slots": 512, "n_map_slots": 273}
    inputs = OpCase(point.model_copy(update={"axes": axes})).inputs()
    sizes = [inputs[name].shape[0] for name in ("k_cache", "next_k_cache", "next_v_cache", "swa_map")]
    assert sizes == [point.axes["n_slots"], 512, 512, 273]
    assert int(inputs["slots"].max()) < 273
    assert int(inputs["swa_map"].max()) < 512

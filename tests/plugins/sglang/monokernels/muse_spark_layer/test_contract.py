# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Muse Spark's layer contract: the sizes of the caches and the slot table a server passes."""

from tests.op_case import OpCase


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

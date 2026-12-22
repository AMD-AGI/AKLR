# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.contract.semantics import (
    Deepseekv41KeyLensDistribution,
    Deepseekv41KeyTableDistribution,
    DType,
)

_TAG = torch.iinfo(torch.int32).min


def _pair(top_hi, window_hi):
    table = Deepseekv41KeyTableDistribution(
        top_hi=top_hi, window_hi=window_hi, comp_slots=4096, swa_slots=1024
    )
    lens = Deepseekv41KeyLensDistribution(top_hi=top_hi, window_hi=window_hi, width=640)
    return table, lens


@pytest.mark.parametrize("top_hi, window_hi", [(512, 128), (0, 640)], ids=["compressed", "window_only"])
def test_key_table_and_lens_agree(top_hi, window_hi):
    table_d, lens_d = _pair(top_hi, window_hi)
    table = table_d.sample((8, 640), DType.INT32, torch.Generator().manual_seed(2))
    lens = lens_d.sample((2, 8), DType.INT32, torch.Generator().manual_seed(5))
    assert table_d.contains(table, DType.INT32) and lens_d.contains(lens, DType.INT32)
    for row in range(8):
        n_keys, n_top = int(lens[0, row]), int(lens[1, row])
        keys = table[row].long()
        assert (keys[:n_top] < -1).all()
        assert ((keys[n_top:n_keys] >= 0) & (keys[n_top:n_keys] < 1024)).all()
        assert (keys[n_keys:] == -1).all()
        assert ((keys[:n_top] & 0x7FFFFFFF) < 4096).all()
    assert int(lens[0].max()) == top_hi + window_hi
    if top_hi:
        assert int(lens[1].max()) == top_hi


def test_key_table_rejects_a_top_row_after_a_window_slot():
    table_d, _ = _pair(512, 128)
    table = table_d.sample((4, 640), DType.INT32, torch.Generator().manual_seed(0))
    table[0, 600] = 3 | _TAG
    assert not table_d.contains(table, DType.INT32)


def test_key_table_rejects_top_rows_without_a_compressed_cache():
    table_d, _ = _pair(0, 640)
    table = torch.full((1, 640), -1, dtype=torch.int32)
    table[0, 0] = 3 | _TAG
    assert not table_d.contains(table, DType.INT32)


def test_key_lens_rejects_more_window_keys_than_the_window():
    _, lens_d = _pair(512, 128)
    assert not lens_d.contains(torch.tensor([[600], [400]], dtype=torch.int32), DType.INT32)
    assert lens_d.contains(torch.tensor([[640], [512]], dtype=torch.int32), DType.INT32)


def test_key_lens_refuses_to_draw_past_the_width():
    lens_d = Deepseekv41KeyLensDistribution(top_hi=512, window_hi=128, width=639)
    with pytest.raises(ValueError, match="past the table's 639"):
        lens_d.sample((2, 4), DType.INT32, torch.Generator().manual_seed(0))

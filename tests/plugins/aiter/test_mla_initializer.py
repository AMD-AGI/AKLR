# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The inputs of the MLA operator where there is no GPU, as when its kernels are compiled ahead."""

import sys

import torch

from aklr.plugins.aiter.mla import initializer


def test_the_schedule_is_made_without_a_gpu_and_without_aiter(monkeypatch):
    monkeypatch.setitem(sys.modules, "aiter", None)  # importing it fails
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    inputs = {
        "q": torch.empty(6, 4, 8),
        "kv_buffer": torch.empty(6, 1, 1, 8),
        "max_seqlen_q": 3,
        "kv_indptr": torch.tensor([0, 3, 6]),
    }
    plain = initializer._plain_schedule(inputs)
    assert plain.pop("num_kv_splits") == 256
    assert list(plain) == list(initializer.SCHEDULE)
    assert plain["reduce_final_map"].shape == (6, 2)
    sparse = initializer._sparse_schedule(inputs, 3)
    assert sparse["reduce_final_map"].shape == (initializer.MAX_ROWS, 2)

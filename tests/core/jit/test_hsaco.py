# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest
import torch

from aklr.core.jit import hsaco


@pytest.mark.parametrize(("hip", "available"), [("7.2", True), (None, False)], ids=["rocm", "not_rocm"])
def test_is_available_on_rocm_only(monkeypatch: pytest.MonkeyPatch, hip: str | None, available: bool) -> None:
    monkeypatch.setattr(torch.version, "hip", hip)
    assert hsaco.is_available() is available

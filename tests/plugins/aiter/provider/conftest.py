# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.plugins.aiter import provider


@pytest.fixture
def aklr_started(monkeypatch: pytest.MonkeyPatch) -> None:
    """AKLR started in this process, so the provider answers aiter's ``select``."""
    monkeypatch.setattr(provider, "ready", lambda: True)

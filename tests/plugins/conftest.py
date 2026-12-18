# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace

import pytest

from aklr.plugins import declare


@pytest.fixture
def logged(monkeypatch):
    """The lines the plugins log of what they serve and what they do not, as text."""
    lines: list[str] = []
    log = SimpleNamespace(info=lambda text, *values, **how: lines.append(text % values))
    monkeypatch.setattr(declare, "logger", log)
    return lines

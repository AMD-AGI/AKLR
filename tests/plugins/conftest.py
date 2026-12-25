# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
from types import ModuleType

import pytest


class AiterPlugin:
    """aiter's plugin interface as AKLR's provider uses it: the providers aiter asks, in order."""

    def __init__(self) -> None:
        self.enabled: tuple[str, ...] = ()
        self.kill_switch = False
        self.sources: list[str] = []

    def status(self) -> dict:
        return {"enabled": self.enabled, "kill_switch": self.kill_switch}

    def configure(self, *, source: str, enable) -> None:
        self.enabled = tuple(enable)
        self.sources.append(source)


@pytest.fixture
def aiter_plugin(monkeypatch):
    """An aiter whose plugin interface (``aiter.plugin``) stands in for the real one."""
    plugin = AiterPlugin()
    aiter = ModuleType("aiter")
    aiter.plugin = plugin
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.plugin", plugin)
    return plugin

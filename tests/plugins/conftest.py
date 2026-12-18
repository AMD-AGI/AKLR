# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import sys
from types import ModuleType

import pytest


class AiterPlugin:
    """aiter's plugin interface as AKLR uses it: the providers aiter asks, in order, and its account of them
    (``status()``: its kill switch, where its configuration came from, and per routed op the providers eligible)."""

    def __init__(self) -> None:
        self.enabled: tuple[str, ...] = ()
        self.sources: list[str] = []
        self.kill_switch = False
        self.routed_ops = {"rmsnorm": 2, "gemm_a16w16": 1}

    def status(self) -> dict:
        eligible = () if self.kill_switch else self.enabled
        return {
            "enabled": self.enabled,
            "kill_switch": self.kill_switch,
            "config_source": self.sources[-1] if self.sources else "default-deny",
            "routed_ops": {
                op: {"version": version, "eligible": eligible, "ineligible": {}}
                for op, version in self.routed_ops.items()
            },
        }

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

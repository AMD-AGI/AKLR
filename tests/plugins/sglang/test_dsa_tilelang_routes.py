# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DSA backend's tilelang sparse MLA route (DeepseekSparseAttnBackend._forward_tilelang, sglang 0.5.23): the
sglang builds whose target it hooks."""

import pkgutil
import sys
from types import ModuleType, SimpleNamespace

from aklr.plugins.sglang import hook

TARGET = "sglang.srt.layers.attention.dsa_backend.DeepseekSparseAttnBackend._forward_tilelang"


def test_the_route_admits_the_dev_build_the_image_runs(monkeypatch):
    """sglang 0.5.23.dev20261120, a pre-release of 0.5.23, which an exact "0.5.23" does not admit."""
    registered = []
    registry = ModuleType("sglang.srt.plugins.hook_registry")
    registry.HookType = SimpleNamespace(AROUND="around")
    registry.HookRegistry = SimpleNamespace(register=lambda *args: registered.append(args))
    monkeypatch.setitem(sys.modules, registry.__name__, registry)
    # external distribution metadata and Python resolution, not AKLR routing internals
    monkeypatch.setattr(hook, "version", lambda dist: "0.5.23.dev20261120+g28e5763574")
    monkeypatch.setattr(pkgutil, "resolve_name", lambda target: None)
    hook.install()
    assert TARGET in [name for name, _, _ in registered]

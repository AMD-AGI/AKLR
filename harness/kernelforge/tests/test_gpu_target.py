# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The GPU target falls back to gfx942 when neither rocminfo nor torch can name the card."""

from __future__ import annotations

import subprocess
import sys
import types

from kernel_agents import config


def test_a_torch_built_without_gpu_support_falls_back(monkeypatch):
    def no_rocminfo(*args, **kwargs):
        raise FileNotFoundError("rocminfo")

    def no_device(index):
        raise AssertionError("Torch not compiled with CUDA enabled")

    monkeypatch.setattr(subprocess, "run", no_rocminfo)
    cpu_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_properties=no_device))
    monkeypatch.setitem(sys.modules, "torch", cpu_torch)
    assert config._detect_gpu_target() == "gfx942"

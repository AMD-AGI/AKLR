# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The vLLM plugin as vLLM loads it: register(), the entry point, registers the three ways. Run where vLLM is
installed.
"""

from importlib.metadata import entry_points

import pytest

from aklr.plugins import vllm as plugin

pytest.importorskip("vllm")


@pytest.fixture
def without_aiter(monkeypatch):
    """The aiter side of register() off: enabling AKLR's provider in aiter is not what is tested here."""
    monkeypatch.setenv("AKLR_PLUGIN_AITER", "0")


def test_vllm_finds_register_among_its_plugins():
    (entry,) = [entry for entry in entry_points(group="vllm.general_plugins") if entry.name == "aklr"]
    assert entry.load() is plugin.register


def test_register_registers_what_the_three_ways_declare_and_again_changes_nothing(without_aiter, logged):
    from vllm import ModelRegistry
    from vllm.model_executor.custom_op import op_registry_oot

    plugin.register()
    ops, architectures, lines = dict(op_registry_oot), dict(ModelRegistry.models), list(logged)
    assert lines and all(" serves " in line for line in lines)
    plugin.register()  # vLLM loads its plugins in each of its processes, and may do so twice in one
    assert op_registry_oot == ops and ModelRegistry.models == architectures and logged == lines * 2


def test_with_the_vllm_switch_off_register_leaves_vllm_as_it_is(without_aiter, monkeypatch, logged):
    from vllm import ModelRegistry
    from vllm.model_executor.custom_op import op_registry_oot

    before = dict(ModelRegistry.models)
    monkeypatch.setenv("AKLR_PLUGIN_VLLM", "0")
    plugin.register()
    assert not logged and not op_registry_oot and ModelRegistry.models == before

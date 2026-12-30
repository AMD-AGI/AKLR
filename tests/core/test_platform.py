# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the framework asks of where it runs: a switch in the environment, the versions installed, and
the machine its GPU is.
"""

from importlib import metadata
from types import SimpleNamespace

import pytest
import torch

from aklr.core.platform import env
from aklr.core.platform.device import Arch, Machine, arch, machine
from aklr.core.platform.env import env_flag
from aklr.core.platform.versions import unsatisfied_requirements, version

SWITCH = "AKLR_TEST_SWITCH"


@pytest.mark.parametrize(
    ("value", "default", "on"),
    [(None, True, True), (None, False, False), ("1", False, True), ("0", True, False)],
)
def test_a_switch_is_what_it_is_set_to_and_its_default_where_it_is_not_set(monkeypatch, value, default, on):
    monkeypatch.delenv(SWITCH, raising=False)
    if value is not None:
        monkeypatch.setenv(SWITCH, value)
    assert env_flag(SWITCH, default=default) is on


def test_a_switch_set_to_anything_but_0_or_1_raises(monkeypatch):
    monkeypatch.setenv(SWITCH, "yes")
    with pytest.raises(ValueError, match=f"{SWITCH}='yes': a switch is 0 or 1"):
        env_flag(SWITCH)


def test_a_declared_variable_is_read_as_it_is_set_now_and_another_is_no_attribute(monkeypatch):
    monkeypatch.delenv("AKLR_DISABLE_JIT", raising=False)
    assert env.AKLR_DISABLE_JIT is False
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    assert env.AKLR_DISABLE_JIT is True
    with pytest.raises(AttributeError, match="AKLR_NOT_DECLARED"):
        _ = env.AKLR_NOT_DECLARED


def test_what_the_installed_libraries_miss_of_a_requires_is_told():
    installed = version("torch")
    assert installed == metadata.version("torch") and version("no_such_library") is None
    assert unsatisfied_requirements({"torch": ">=0"}) == []
    assert unsatisfied_requirements({"torch": "==0.0.1", "no_such_library": ">=1"}) == [
        f"torch {installed} is not ==0.0.1",
        "no_such_library is not installed, >=1 is required",
    ]


@pytest.mark.parametrize(
    ("built_with", "hipcc", "ninja", "installed"),
    [
        ("7.15.26333-abc", True, True, "7.15.26333"),
        (None, True, True, None),  # torch is not built with HIP
        ("7.15.26333-abc", False, True, None),  # nothing to compile a hip kernel with
        ("7.15.26333-abc", True, False, None),
    ],
)
def test_hip_is_at_the_version_torch_was_built_with_and_not_installed_where_it_cannot_be_compiled(
    monkeypatch, tmp_path, built_with, hipcc, ninja, installed
):
    from torch.utils import cpp_extension

    if hipcc:
        (tmp_path / "bin").mkdir()
        (tmp_path / "bin" / "hipcc").write_text("")
    monkeypatch.setattr(torch.version, "hip", built_with)
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path))
    monkeypatch.setattr(cpp_extension, "is_ninja_available", lambda: ninja)
    try:
        version.cache_clear()
        assert version("hip") == installed
    finally:
        version.cache_clear()  # what the tests after ask is read anew


@pytest.mark.parametrize(
    ("built_with", "tools", "installed"),
    [
        ("7.15.26333-abc", ("clang", "ld.lld", "llvm-readelf"), "7.15.26333"),
        (None, ("clang", "ld.lld", "llvm-readelf"), None),  # torch is not built with HIP
        ("7.15.26333-abc", ("clang", "llvm-readelf"), None),  # nothing to link a code object with
        ("7.15.26333-abc", (), None),
    ],
)
def test_asm_is_at_the_version_torch_was_built_with_and_not_installed_where_it_cannot_be_assembled(
    monkeypatch, tmp_path, built_with, tools, installed
):
    from torch.utils import cpp_extension

    (tmp_path / "lib" / "llvm" / "bin").mkdir(parents=True)
    for tool in tools:
        (tmp_path / "lib" / "llvm" / "bin" / tool).write_text("")
    monkeypatch.setattr(torch.version, "hip", built_with)
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path))
    try:
        version.cache_clear()
        assert version("asm") == installed
    finally:
        version.cache_clear()  # what the tests after ask is read anew


def a_gpu(monkeypatch, name: str, arch_name: str) -> None:
    """Has torch give its first device this name and this arch."""
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: name)
    properties = SimpleNamespace(gcnArchName=f"{arch_name}:sramecc+:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: properties)


def test_a_gpu_is_of_an_arch_and_a_machine_aklr_knows(monkeypatch):
    a_gpu(monkeypatch, "AMD Instinct MI355X", "gfx950")
    assert (arch(0), machine(0)) == (Arch.GFX950, Machine.MI355X) == ("gfx950", "MI355X")
    assert all(known.arch in Arch for known in Machine)  # each machine has its arch


@pytest.mark.parametrize(
    ("name", "arch_name", "error"),
    [
        ("AMD Instinct MI250X / MI250", "gfx90a", "arch, gfx90a, is none AKLR knows"),
        # a virtual function is not taken for an MI300X
        ("AMD Instinct MI300X VF", "gfx942", "'AMD Instinct MI300X VF', is no machine AKLR knows"),
        ("AMD Radeon Graphics", "gfx942", "'AMD Radeon Graphics', is no machine AKLR knows"),
        ("AMD Instinct MI355X", "gfx942", "is gfx942: AKLR knows MI355X as gfx950"),
    ],
)
def test_a_gpu_aklr_does_not_know_raises_and_is_taken_for_none_like_it(monkeypatch, name, arch_name, error):
    a_gpu(monkeypatch, name, arch_name)
    with pytest.raises(ValueError, match=error):
        (arch(0), machine(0))

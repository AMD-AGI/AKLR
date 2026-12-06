# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import pytest

from aklr.core.platform import toolchain


@pytest.mark.parametrize(
    ("installed", "unmet"),
    [
        ("3.8.0", None),
        ("3.8.0+amd.rocm7.2.0.git89002410", None),
        ("3.8.0.dev20260901", None),
        ("3.7.0", "triton 3.7.0 is not >=3.8"),
        (None, "triton is not installed, >=3.8 is required"),
    ],
    ids=["release", "local", "dev", "older", "missing"],
)
def test_unmet_requirement(monkeypatch: pytest.MonkeyPatch, installed: str | None, unmet: str | None) -> None:
    """A dev build or a local one counts as its release."""
    monkeypatch.setattr(toolchain, "toolchain_version", lambda name: installed)
    assert toolchain.unmet_requirement({"triton": ">=3.8"}) == unmet
    assert toolchain.unmet_requirement({}) is None


def test_toolchain_version_of_no_module_is_none() -> None:
    assert toolchain.toolchain_version("no_such_toolchain") is None


@pytest.mark.parametrize(
    ("library", "distribution"), [("aiter", "amd-aiter"), ("mori", "amd_mori"), ("sglang", "sglang")]
)
@pytest.mark.parametrize(
    ("installed", "version"), [(True, "1.2.4"), (False, None)], ids=["installed", "missing"]
)
def test_a_library_is_its_distribution_not_imported(
    monkeypatch: pytest.MonkeyPatch, library: str, distribution: str, installed: bool, version: str | None
) -> None:
    """A library's version comes from its distribution's metadata: importing aiter loads its JIT
    modules, importing mori sizes its heap, importing sglang its runtime."""
    import importlib.metadata

    def metadata_version(name: str) -> str:
        assert name == distribution
        if not installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return "1.2.4"

    monkeypatch.setattr(importlib.metadata, "version", metadata_version)
    monkeypatch.setattr(toolchain.importlib, "import_module", lambda name: pytest.fail(f"imported {name}"))
    assert toolchain.toolchain_version(library) == version


@pytest.mark.parametrize(
    ("torch_hip", "version"),
    [("7.15.26333", "7.15.26333"), ("7.15.26333-dd7f95766", "7.15.26333"), (None, None)],
    ids=["release", "build_suffix", "not_rocm"],
)
def test_hip_is_the_hip_torch_was_built_with(
    monkeypatch: pytest.MonkeyPatch, torch_hip: str | None, version: str | None
) -> None:
    """No ``hip`` module exists: the hip toolchain is ``torch.version.hip``, which a
    specifier reads once its build suffix is dropped."""
    import torch

    monkeypatch.setattr(torch.version, "hip", torch_hip)
    assert toolchain.toolchain_version("hip") == version
    expected = None if version else "hip is not installed, >=7.15 is required"
    assert toolchain.unmet_requirement({"hip": ">=7.15"}) == expected

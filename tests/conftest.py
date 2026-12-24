# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib
import shutil
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from aklr.core.operator import Operator
from aklr.core.platform.versions import version

OPERATOR_FILE = Path(__file__).parent / "fake_op" / "operator.py"
DIST_OPERATOR_FILE = Path(__file__).parent / "fake_op" / "dist_operator.py"


@pytest.fixture(autouse=True)
def kernel_cache(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The directory kernels are built into: the test's own, not the user's cache."""
    directory = tmp_path_factory.mktemp("kernels")
    monkeypatch.setenv("AKLR_KERNEL_CACHE_DIR", str(directory))
    return directory


@pytest.fixture
def hip_version(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The version hip and asm are at: torch is taken to be built with it, on any machine."""
    monkeypatch.setattr(torch.version, "hip", "7.15.26333-abc")
    version.cache_clear()
    yield "7.15.26333"
    version.cache_clear()  # what the tests after ask is read anew


@pytest.fixture
def operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[type[Operator]]:
    """The made-up operator, defined in a copy of its file in the test's own empty directory, which is
    so the operator's directory: its kernels and results are put there.
    """
    shutil.copy(OPERATOR_FILE, tmp_path)
    monkeypatch.syspath_prepend(tmp_path.parent)
    yield importlib.import_module(f"{tmp_path.name}.operator").Sum
    del sys.modules[f"{tmp_path.name}.operator"], sys.modules[tmp_path.name]


@pytest.fixture
def dist_operator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[type[Operator]]:
    """The made-up operator several GPUs compute, defined as operator is, in a directory of its own."""
    directory = tmp_path.with_name(f"{tmp_path.name}_dist")
    directory.mkdir()
    shutil.copy(DIST_OPERATOR_FILE, directory / "operator.py")
    monkeypatch.syspath_prepend(directory.parent)
    yield importlib.import_module(f"{directory.name}.operator").AllSum
    del sys.modules[f"{directory.name}.operator"], sys.modules[directory.name]

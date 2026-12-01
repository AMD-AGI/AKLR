# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

from aklr.core.jit import hip_extension

_FILL_SOURCE = """\
// fill(out, value): an extension with no device code.
#include <ATen/ATen.h>
#include <torch/library.h>

namespace {
void fill(at::Tensor &out, double value) { out.fill_(value); }
} // namespace

#define TORCH_LIBRARY_EXPAND(ns, m) TORCH_LIBRARY(ns, m)
TORCH_LIBRARY_EXPAND(TORCH_EXTENSION_NAME, m) {
    m.def("fill(Tensor(a!) out, float value) -> ()", &fill);
}
"""


def _load(name: str, root: Path) -> Path:
    return hip_extension.load_library(name, {"fill.hip": _FILL_SOURCE}, root, "gfx950")


def test_a_library_is_built_once_then_loaded(tmp_path: Path, hip_compiler: list[str]) -> None:
    library = _load("aklr_test_fill_once", tmp_path)
    assert hip_compiler == ["aklr_test_fill_once"]
    torch.ops.aklr_test_fill_once.fill(torch.zeros(4), 2.0)
    assert _load("aklr_test_fill_once", tmp_path) == library
    assert hip_compiler == ["aklr_test_fill_once"]


def test_a_build_clears_a_stale_torch_lock(tmp_path: Path, hip_compiler: list[str]) -> None:
    """A build that died leaves torch's lock file, which would block every later build."""
    library = _load("aklr_test_fill_lock", tmp_path)
    (library.parent / "built").unlink()
    (library.parent / "lock").touch()
    assert _load("aklr_test_fill_lock", tmp_path) == library
    assert not (library.parent / "lock").exists()
    assert hip_compiler == ["aklr_test_fill_lock"] * 2


def test_a_library_that_does_not_load_is_a_runtime_error(
    tmp_path: Path, hip_compiler: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """dlopen's error, such as an undefined symbol, is the sources' fault."""

    def load(**_: object) -> None:
        raise OSError("undefined symbol: aklr_undefined")

    monkeypatch.setattr(cpp_extension, "load", load)
    with pytest.raises(RuntimeError, match="aklr_test_fill_broken does not load: undefined symbol"):
        _load("aklr_test_fill_broken", tmp_path)


def test_an_arch_builds_into_its_own_directory(tmp_path: Path, hip_compiler: list[str]) -> None:
    library = _load("aklr_test_fill_arch", tmp_path)
    other = hip_extension.load_library("aklr_test_fill_arch2", {"fill.hip": _FILL_SOURCE}, tmp_path, "gfx942")
    assert other.parent != library.parent

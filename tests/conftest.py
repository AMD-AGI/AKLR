# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension

from aklr.core.platform import env
from aklr.core.runtime.builder import (
    BuilderRegistry,
    FlyDSLBuilder,
    HipBuilder,
    HsacoBuilder,
    TritonBuilder,
)
from aklr.core.runtime.dispatch import DispatcherRegistry, FallbackReason, trace
from tests.op_case import OpCase


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """No test module imports the kernel tracer: it would register in pytest's own process."""
    assert "aklr.core.utils.testing" not in sys.modules, (
        "a test module imports aklr.core.utils.testing at collection; import it in the process that times"
    )


@pytest.fixture(autouse=True)
def aklr_env(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Every ``AKLR_*`` variable unset, ``AKLR_KERNEL_CACHE_DIR`` a fresh temporary directory, the
    process's trace read again from ``AKLR_TRACE``, and ``env``'s cached values dropped before and
    after the test."""
    for name in [n for n in os.environ if n.startswith("AKLR_")]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("AKLR_KERNEL_CACHE_DIR", str(tmp_path_factory.mktemp("kernel_cache")))
    trace.cache_clear()
    env.reset_cache()
    yield
    env.reset_cache()


@pytest.fixture(params=OpCase.all(), ids=lambda case: case.contract_id)
def op_case(request: pytest.FixtureRequest) -> OpCase:
    """Each registered contract's ``OpCase`` in turn."""
    return request.param


@pytest.fixture
def builder_registry() -> Iterator[BuilderRegistry]:
    """A fresh process ``BuilderRegistry`` of the committed schemas' builders, installed with ``set_instance``."""
    registry = BuilderRegistry([TritonBuilder(), FlyDSLBuilder(), HipBuilder(), HsacoBuilder()])
    BuilderRegistry.set_instance(registry)
    try:
        yield registry
    finally:
        registry.cleanup()
        BuilderRegistry.set_instance(None)


@pytest.fixture
def hip_compiler(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """torch's extension build without hipcc or a GPU: a build registers each op its sources define
    with ``m.def``, doing nothing when called, and a built library loads as nothing. The names built."""
    built: list[str] = []
    libraries: dict[str, torch.library.Library] = {}

    def load(*, name: str, sources: list[str], build_directory: str, **_: object) -> None:
        Path(build_directory, f"{name}.so").touch()
        built.append(name)
        libraries.pop(name, None)  # a rebuild replaces the library
        library = libraries[name] = torch.library.Library(name, "FRAGMENT")
        for source in sources:
            for definition in re.findall(r'm\.def\(((?:\s*"[^"]*")+)', Path(source).read_text()):
                op_schema = "".join(re.findall(r'"([^"]*)"', definition))
                library.define(op_schema)
                library.impl(
                    op_schema.partition("(")[0], lambda *args, **kwargs: None, "CompositeExplicitAutograd"
                )

    monkeypatch.setattr(cpp_extension, "load", load)
    monkeypatch.setattr(torch.ops, "load_library", lambda path: None)
    if cpp_extension.ROCM_HOME is None:
        monkeypatch.setattr(cpp_extension, "ROCM_HOME", "/opt/rocm")
    yield built
    libraries.clear()


@pytest.fixture(scope="session")
def committed_kernel_cache(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One kernel cache for every init over the committed schemas: kernels are cached
    by content hash, so each is built once per session, not once per test."""
    return tmp_path_factory.mktemp("committed_kernel_cache")


@pytest.fixture
def default_dispatchers(
    builder_registry: BuilderRegistry,
    committed_kernel_cache: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[DispatcherRegistry]:
    """``DispatcherRegistry.default()`` with every dispatcher closed (``NO_SCHEMA``), no
    recorder, building into ``committed_kernel_cache``."""
    monkeypatch.setenv("AKLR_KERNEL_CACHE_DIR", str(committed_kernel_cache))
    env.reset_cache("AKLR_KERNEL_CACHE_DIR")
    registry = DispatcherRegistry.default()
    for dispatcher in registry.dispatchers().values():
        dispatcher.close(FallbackReason.NO_SCHEMA)
    registry.recorder, registry.is_initialized = None, False
    try:
        yield registry
    finally:
        for dispatcher in registry.dispatchers().values():
            dispatcher.close(FallbackReason.NO_SCHEMA)
        registry.recorder, registry.is_initialized = None, False

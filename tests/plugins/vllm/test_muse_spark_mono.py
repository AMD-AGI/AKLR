# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The route on vLLM's Muse Spark monokernel loader, on CPU: vLLM's ``mono`` package is a stand-in (a directory of
sources, its cache set-up and its ``MonoKernels``) and so are the kernel modules, which import FlyDSL and aiter.
With ``--monokernel`` the launches come from AKLR's copy where the installed vLLM's sources are the release's the
copy was taken from; any other vLLM, and ``AKLR_DISABLE``, keeps vLLM's own kernels; a copy that does not import
refuses the deployment, as vLLM's own does. The copy itself is checked against the release's digests, and against
the installed vLLM where there is one."""

import dataclasses
import hashlib
import importlib
import importlib.metadata
import importlib.util
import logging
import sys
import types
from pathlib import Path

import pytest

from aklr.core.platform import env
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.vllm import hook
from aklr.plugins.vllm.models.muse_spark.mono import api

CALLER = "vllm.models.muse_spark.amd.mono.maybe_attach_mono"
CALLEE = "vllm.models.muse_spark.amd.mono._load_kernels"
(DECLARED,) = (declared for declared in hook.routes() if declared.callee == CALLEE)
LOAD = DECLARED.route
KERNELS = f"{api.__package__}.kernels"

# a release of four files, for the stand-in: the route compares digests, whatever the files hold
SOURCES = {
    "__init__.py": b"the loader\n",
    "decoder.py": b"the launches' host side\n",
    "peer.py": b"the peer buffers\n",
    "kernels/k3.py": b"a kernel\n",
}


@dataclasses.dataclass
class Kernels:
    """vLLM's ``MonoKernels``."""

    k3: types.ModuleType
    k5: types.ModuleType
    k5m: types.ModuleType
    attn_frag: types.ModuleType


@pytest.fixture
def vllm_mono(tmp_path, monkeypatch):
    """vLLM's ``mono`` package as the route reads it, its sources the release's; the copy's kernel modules are
    stand-ins. ``cache`` counts vLLM's set-up of a writable FlyDSL cache."""
    for name, text in SOURCES.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_bytes(text)
    digests = {name: hashlib.sha256(text).hexdigest() for name, text in SOURCES.items()}
    monkeypatch.setattr(api, "UPSTREAM", digests)
    cache = []
    module = types.ModuleType("vllm.models.muse_spark.amd.mono")
    vars(module).update(
        {
            "__file__": str(tmp_path / "__init__.py"),
            "_ensure_writable_flydsl_cache": lambda: cache.append(1),
            "MonoKernels": Kernels,
        }
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    for name in api.KERNELS:
        monkeypatch.setitem(sys.modules, f"{KERNELS}.{name}", types.ModuleType(f"{KERNELS}.{name}"))
    return types.SimpleNamespace(directory=tmp_path, cache=cache)


def test_the_route_is_on_the_kernel_loader_of_vllm_0_35_0():
    assert (DECLARED.caller, DECLARED.versions, DECLARED.group) == (CALLER, ("0.35.0",), None)
    assert LOAD.__module__ == api.__name__


def test_the_launches_come_from_aklrs_copy(vllm_mono):
    kernels, missing = LOAD()
    assert missing is None
    assert isinstance(kernels, Kernels)
    assert all(getattr(kernels, name) is sys.modules[f"{KERNELS}.{name}"] for name in api.KERNELS)
    assert vllm_mono.cache == [1]


@pytest.mark.parametrize("name", sorted(SOURCES))
@pytest.mark.parametrize("how", ["changed", "missing"])
def test_a_vllm_whose_sources_are_not_the_release_s_keeps_its_own_kernels(vllm_mono, caplog, name, how):
    """A build that reports the release and carries other sources (a patched image): the copy was written against
    the release's, so vLLM's kernels run, and the log names the files."""
    if how == "changed":
        (vllm_mono.directory / name).write_bytes(SOURCES[name] + b"# patched\n")
    else:
        (vllm_mono.directory / name).unlink()
    with caplog.at_level(logging.WARNING, logger=api.__name__):
        assert LOAD() is FallbackReason.OUT_OF_CONTRACT
    assert name in caplog.text
    assert api.changed_sources(vllm_mono.directory) == [name]
    assert vllm_mono.cache == []


def test_aklr_disable_keeps_vllms_kernels(vllm_mono, monkeypatch):
    monkeypatch.setenv("AKLR_DISABLE", f"{api.ROUTE_ID},vllm_dcp_query_gather@1.0")
    env.reset_cache("AKLR_DISABLE")
    assert LOAD() is FallbackReason.DISABLED
    assert vllm_mono.cache == []
    # another route's id leaves this one on
    monkeypatch.setenv("AKLR_DISABLE", "vllm_dcp_query_gather@1.0")
    env.reset_cache("AKLR_DISABLE")
    assert LOAD()[1] is None


def test_a_copy_that_does_not_import_refuses_the_deployment(vllm_mono, monkeypatch):
    """vLLM's loader answers a failed import with a reason, and every rank then refuses the deployment: the copy
    answers the same way, and no rank runs vLLM's kernels beside a rank on the copy's."""
    monkeypatch.setitem(sys.modules, f"{KERNELS}.k5m", None)
    kernels, missing = LOAD()
    assert kernels is None
    assert "k5m" in missing and f"AKLR_DISABLE={api.ROUTE_ID}" in missing


def test_the_copy_is_the_kernel_files_of_the_release():
    """Every file under ``kernels/`` is listed with its digest in vLLM 0.35.0, and is that file unchanged: a
    kernel AKLR changes is listed in ``VENDORED.md`` and taken out of this comparison."""
    copy = Path(api.__file__).parent
    listed = sorted(name for name in api.UPSTREAM if name.startswith("kernels/"))
    assert sorted(path.relative_to(copy).as_posix() for path in (copy / "kernels").glob("*.py")) == listed
    assert [name for name in api.changed_sources(copy) if name in listed] == []


def test_the_installed_vllm_s_sources_are_the_ones_the_copy_was_taken_from():
    try:
        installed = hook.vllm_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("vllm is not installed")
    if installed not in DECLARED.versions:
        pytest.skip(f"the copy is of vLLM {', '.join(DECLARED.versions)}")
    spec = importlib.util.find_spec("vllm.models.muse_spark.amd.mono")
    assert api.changed_sources(Path(spec.origin).parent) == []


def test_the_copy_imports_where_flydsl_and_aiter_s_helpers_are():
    pytest.importorskip("flydsl.compiler")
    pytest.importorskip("aiter.ops.flydsl.kernels.buffer_ops")
    modules = {name: importlib.import_module(f"{KERNELS}.{name}") for name in api.KERNELS}
    assert all(callable(modules[name].build_vllm) for name in ("k3", "k5", "k5m"))
    assert modules["attn_frag"].VLLM_MAX_KEYS > 0

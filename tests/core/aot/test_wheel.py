# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import sys
import zipfile
from importlib import metadata
from pathlib import Path

import pytest

from aklr.core.aot import Toolchain, pack, use_prebuilt
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget

_TARGET = DeviceTarget.from_names("gfx950", "MI355X")
_VERSIONS = {"aklr": "0.1.dev5+g80bda18", "torch": "2.11.0+rocm10", "triton": "3.8.0", "flydsl": "0.5.3"}


@pytest.fixture
def wheel(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A wheel of one HIP library and one Triton code object."""
    monkeypatch.setattr(metadata, "version", _VERSIONS.__getitem__)
    root = tmp_path / "cache"
    caches = Toolchain.cache_env(root)
    for variable, name in (
        ("AKLR_KERNEL_CACHE_DIR", "hip/kernel.so"),
        ("TRITON_CACHE_DIR", "key/fill.hsaco"),
    ):
        file = Path(caches[variable], name)
        file.parent.mkdir(parents=True)
        file.write_bytes(name.encode())
    return pack(root, _TARGET, tmp_path)


class TestPack:
    def test_the_wheel_is_of_one_architecture_and_of_the_versions_that_compiled_it(self, wheel: Path) -> None:
        assert wheel.name.startswith("aklr_prebuilt-0.1.dev5+g80bda18.gfx950-cp3")
        (described,) = metadata.distributions(name="aklr-prebuilt", path=[str(wheel)])
        assert described.metadata["Version"] == "0.1.dev5+g80bda18.gfx950"
        assert described.requires == [f"{name}=={version}" for name, version in _VERSIONS.items()]

    def test_the_wheel_records_every_file(self, wheel: Path) -> None:
        with zipfile.ZipFile(wheel) as archive:
            (record,) = (name for name in archive.namelist() if name.endswith(".dist-info/RECORD"))
            rows = {
                name: digest for name, digest, _ in csv.reader(io.StringIO(archive.read(record).decode()))
            }
            assert rows.keys() == set(archive.namelist())
            assert rows.pop(record) == ""
            for name, digest in rows.items():
                sha256 = base64.urlsafe_b64encode(hashlib.sha256(archive.read(name)).digest())
                assert digest == f"sha256={sha256.rstrip(b'=').decode()}"


class TestUsePrebuilt:
    @pytest.fixture(autouse=True)
    def _nothing_is_prebuilt(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        elsewhere = [entry for entry in sys.path if not Path(entry, "aklr_prebuilt").exists()]
        monkeypatch.setattr(sys, "path", elsewhere)
        for name in Toolchain.cache_env(tmp_path):
            monkeypatch.setenv(name, "")  # restores what use_prebuilt sets
            monkeypatch.delenv(name)
        env.reset_cache()

    def test_an_installed_wheel_becomes_the_cache(
        self, wheel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site = tmp_path / "site"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(site)
        monkeypatch.syspath_prepend(site)
        use_prebuilt()
        assert (env.AKLR_KERNEL_CACHE_DIR / "hip/kernel.so").read_bytes() == b"hip/kernel.so"
        assert Path(os.environ["TRITON_CACHE_DIR"], "key/fill.hsaco").is_file()

    def test_a_cache_the_environment_names_stays(
        self, wheel: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        site = tmp_path / "site"
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(site)
        monkeypatch.syspath_prepend(site)
        monkeypatch.setenv("TRITON_CACHE_DIR", "/mine")
        use_prebuilt()
        assert os.environ["TRITON_CACHE_DIR"] == "/mine"

    def test_without_a_wheel_the_environment_stays(self) -> None:
        before = dict(os.environ)
        use_prebuilt()
        assert dict(os.environ) == before

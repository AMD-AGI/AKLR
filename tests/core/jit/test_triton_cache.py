# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("triton")

from aklr.core.jit.triton_cache import RelocatableCache


class TestRelocatableCache:
    def test_a_group_is_found_where_its_directory_was_moved(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "built"))
        built = RelocatableCache("key")
        built.put_group("fill", {"fill.hsaco": built.put(b"code", "fill.hsaco")})
        (tmp_path / "built").rename(tmp_path / "moved")
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "moved"))
        moved = RelocatableCache("key")
        assert moved.get_group("fill") == {"fill.hsaco": str(tmp_path / "moved/key/fill.hsaco")}

    def test_a_group_missing_a_file_is_not_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
        cache = RelocatableCache("key")
        assert cache.get_group("fill") is None
        cache.put_group("fill", {"fill.hsaco": str(tmp_path / "key/fill.hsaco")})
        assert cache.get_group("fill") is None

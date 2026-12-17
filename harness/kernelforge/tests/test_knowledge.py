# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Tests for knowledge base loader."""

from pathlib import Path

import pytest

from kernel_agents.knowledge import load_knowledge, load_knowledge_for_backend


@pytest.fixture
def kb_dir(tmp_path: Path) -> Path:
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared" / "gpu_arch_gfx950.md").write_text("# gfx950\nshared arch notes\n")
    for backend in ("triton", "flydsl", "hip"):
        (tmp_path / backend).mkdir()
        (tmp_path / backend / "pitfalls.md").write_text(f"# {backend} pitfalls\n" + "tile notes " * 20)
    return tmp_path


def test_load_all_knowledge(kb_dir):
    kb = load_knowledge(kb_dir)
    assert any("shared/" in k for k in kb)
    assert any("triton/" in k for k in kb)


def test_load_subdirs_only(kb_dir):
    kb = load_knowledge(kb_dir, subdirs=["shared", "hip"])
    assert any("hip/" in k for k in kb)
    assert not any("triton/" in k for k in kb)


def test_load_backend_formatted(kb_dir):
    content = load_knowledge_for_backend("triton", kb_dir)
    assert "pitfalls" in content.lower()
    assert len(content) > 100


def test_missing_backend(kb_dir):
    content = load_knowledge_for_backend("nonexistent", kb_dir)
    assert "shared" in content or content == ""

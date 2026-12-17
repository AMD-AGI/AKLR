# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""experiments_dir must be overridable off the repo tree.

Per-iteration experiment JSONs must be redirectable off a full/read-only repo mount: they
default under project_root/experiments (the repo mount), and the env override lets a run
redirect that bookkeeping to scratch (e.g. a large container overlay).
"""

from __future__ import annotations

from pathlib import Path

from kernel_agents.config import Config


def test_env_override_redirects_experiments_dir(monkeypatch):
    monkeypatch.setenv("KERNEL_AGENTS_EXPERIMENTS_DIR", "/scratch/kf_experiments")
    c = Config.from_env()
    assert c.experiments_dir == Path("/scratch/kf_experiments")


def test_default_is_under_project_root(monkeypatch):
    monkeypatch.delenv("KERNEL_AGENTS_EXPERIMENTS_DIR", raising=False)
    c = Config.from_env()
    assert c.experiments_dir == c.project_root / "experiments"


def test_explicit_override_beats_env(monkeypatch):
    # A caller-supplied experiments_dir must win over the env default hook.
    monkeypatch.setenv("KERNEL_AGENTS_EXPERIMENTS_DIR", "/scratch/env")
    c = Config(experiments_dir=Path("/explicit"))
    assert c.experiments_dir == Path("/explicit")

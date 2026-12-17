# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""kernelforge importable from the checkout, a task workspace with a stand-in driver, and an environment each test
gets back as it was."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

# harness/kernelforge/tests/conftest.py -> harness, for the kernelforge package, and harness/kernelforge, for
# kernel_agents
KERNELFORGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(KERNELFORGE.parent), str(KERNELFORGE)]

pytest.importorskip("click")
pytest.importorskip("yaml")

DRIVER = """
import argparse
import sys
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bench-mode", action="store_true")
    parser.add_argument("--profile-run", action="store_true")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    kernel = {}
    exec((WORKSPACE / "kernel.py").read_text(), kernel)
    if args.profile_run:
        return 0
    if args.bench_mode:
        for case, ms in kernel["TIMES"].items():
            print(f"case_ms: {case} {ms:.6f}")
        print(f"median_ms: {sum(kernel['TIMES'].values()):.6f}")
        return 0
    if not kernel["CORRECT"]:
        print("aklr_findings: m=8 numeric_mismatch")
    print(f"allclose: {kernel['CORRECT']}")
    return 0


sys.exit(main())
"""

KERNEL = 'TIMES = {"m=8": 1.0, "m=16": 2.0}\nCORRECT = True\n'


@pytest.fixture(autouse=True)
def _environment_restored():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def _git(workspace: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(workspace), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def git():
    return _git


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A forge_task workspace: kernel.py, driver.py and program.md in one commit, forge_experiments/ ignored."""
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "kernel.py").write_text(KERNEL)
    (root / "driver.py").write_text(DRIVER)
    (root / "program.md").write_text("# Task\nMake the kernel faster.\n")
    (root / ".gitignore").write_text("__pycache__/\n*.pyc\n*.log\nforge_experiments/\n.stop\n")
    _git(root, "init", "-q")
    _git(root, "config", "user.name", "test")
    _git(root, "config", "user.email", "test@local")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "task")
    return root

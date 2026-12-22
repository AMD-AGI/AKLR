# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import subprocess

import pytest


@pytest.fixture
def empty_repo(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(tmp_path),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "--allow-empty",
            "-qm",
            "empty repository",
        ],
        check=True,
    )
    (tmp_path / "aklr/plugins").mkdir(parents=True)  # the scope lists the op directories
    monkeypatch.chdir(tmp_path)
    return tmp_path

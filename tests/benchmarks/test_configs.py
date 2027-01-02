# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The configurations of benchmarks/, which CI would otherwise only read on a GPU machine."""

import shlex
import sys
from pathlib import Path

import pytest
import yaml

_REPO = Path(__file__).resolve().parents[2]
_CONFIGS = _REPO / "benchmarks/configs"
sys.path.insert(0, str(_REPO / "benchmarks"))  # its programs import each other by their names

from task import _load_config  # noqa: E402 - found only with the path above


@pytest.mark.parametrize(
    "file", sorted(_CONFIGS.rglob("*.yaml")), ids=lambda file: str(file.relative_to(_CONFIGS))
)
def test_configuration_can_be_read(file):
    for server in _load_config(file, gpu_ids=[0]).servers:
        assert shlex.split(server.server_args)


def test_workflow_lists_every_model_framework_and_task():
    workflow = yaml.safe_load((_REPO / ".github/workflows/e2e-perf-ci.yaml").read_text())
    inputs = workflow[True]["workflow_dispatch"]["inputs"]  # yaml reads the key "on" as True
    files = [file.relative_to(_CONFIGS) for file in _CONFIGS.rglob("*.yaml")]
    assert set(inputs["model"]["options"]) == {"all", *(file.parts[0] for file in files)}
    assert set(inputs["framework"]["options"]) == {"all", *(file.parts[1] for file in files)}
    assert set(inputs["task"]["options"]) == {"all", *(file.stem.split(".", 1)[1] for file in files)}

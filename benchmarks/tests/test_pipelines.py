# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""The local pipelines hand their plan stage every argument plan.build reads, naming the one group they run."""

from __future__ import annotations

import inspect
import re

import pytest
from accuracy import pipeline as accuracy_pipeline
from e2e_perf import pipeline as e2e_pipeline
from utils.gh import ConfigError


@pytest.mark.parametrize("pipeline", [e2e_pipeline, accuracy_pipeline], ids=["e2e_perf", "accuracy"])
def test_a_pipeline_plans_its_one_group_with_every_argument_build_reads(pipeline, tmp_path, monkeypatch):
    real_build = pipeline.plan.build
    reads = set(re.findall(r"args\.(\w+)", inspect.getsource(real_build)))
    given = {}

    def build(args):
        given.update(vars(args))
        raise ConfigError("stop before resolving the group")

    monkeypatch.setattr(pipeline.plan, "build", build)
    hub = tmp_path / "hub"
    hub.mkdir()
    argv = ["--model", "glm53-fp8", "--target", "mi355x", "--framework", "sglang", "--commit", "c" * 40]
    assert pipeline.main([*argv, "--hub", str(hub), "--out", str(tmp_path / "run")]) == 1
    assert reads <= set(given), (
        f"plan.build reads {sorted(reads - set(given))}, which the pipeline does not pass"
    )
    assert (given["models"], given["targets"], given["frameworks"]) == ("glm53-fp8", "mi355x", "sglang")
    selected = pipeline.plan.groups(
        pipeline.load_config(given["config"]), given["models"], given["frameworks"], given["targets"]
    )
    assert [(group["model"]["id"], group["target"]["id"]) for group in selected] == [("glm53-fp8", "mi355x")]

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""One InferenceX client pin, benchmarks/inferencex.yaml, for every benchmark: none keeps its own."""

from __future__ import annotations

import json

import pytest
import yaml
from accuracy import model_config as accuracy_config
from agentx import serving_config as sc
from e2e_perf import model_config as e2e_config
from utils import inferencex
from utils.gh import ConfigError


def test_every_benchmark_runs_the_pinned_client():
    pin = inferencex.client()
    assert e2e_config.load_config()["client"] == pin
    assert accuracy_config.load_config()["client"]["inferencex"] == pin
    # AgentX's and mono's plans copy the template's client into every run
    assert sc.template()["client"] == pin


def own_pin(path, config, edit):
    data = yaml.safe_load(config.read_text())
    edit(data)
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("benchmark", ["e2e_perf", "accuracy", "agentx"])
def test_a_pin_of_its_own_is_refused(tmp_path, benchmark):
    pin = inferencex.client()
    if benchmark == "e2e_perf":
        with pytest.raises(ConfigError, match="remove client"):
            e2e_config.load_config(
                own_pin(tmp_path / "e2e.yaml", e2e_config.DEFAULT_CONFIG, lambda c: c.update(client=pin))
            )
    elif benchmark == "accuracy":
        path = own_pin(
            tmp_path / "accuracy.yaml",
            accuracy_config.DEFAULT_CONFIG,
            lambda c: c["client"].update(inferencex=pin),
        )
        with pytest.raises(ConfigError, match="client.inferencex"):
            accuracy_config.load_config(path)
    else:
        schema = json.loads(sc.RECIPE_SCHEMA.read_text())
        schema["$defs"]["client"] = {"const": pin}
        path = tmp_path / "serving.schema.json"
        path.write_text(json.dumps(schema))
        with pytest.raises(sc.RecipeError, match="must not pin a client"):
            sc.template(path)

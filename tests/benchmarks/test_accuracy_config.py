# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""accuracy.yaml and the accuracy recipes."""

from __future__ import annotations

import copy

import pytest
import yaml
from accuracy.model_config import (
    DEFAULT_CONFIG,
    NIAH_HEADROOM,
    flag_value,
    groups,
    load_config,
    load_recipe,
    max_model_len,
    niah_fits,
    recipe_errors,
)
from utils.gh import ConfigError


def glm_fp8():
    return next(g for g in groups(load_config()) if g["model"]["id"] == "glm52-fp8")


def test_the_shipped_config_and_recipes_load():
    config = load_config()
    assert [g["model"]["id"] for g in groups(config)] == ["glm52-fp4", "glm52-fp8", "dsv41flash-fp4-tp4"]
    for group in groups(config):
        recipe = load_recipe(group)
        assert niah_fits(
            max(config["suites"]["niah"]["lengths"]), max_model_len(recipe, group["framework"]["id"])
        )


def test_recipes_never_simulate_acceptance_or_load_dummy_weights():
    group = glm_fp8()
    recipe = load_recipe(group)
    simulated = copy.deepcopy(recipe)
    simulated["launch"]["env"]["SGLANG_SIMULATE_ACC_LEN"] = "2.3"
    assert any("synthetic or simulated" in e for e in recipe_errors(simulated, group))
    dummy = copy.deepcopy(recipe)
    dummy["launch"]["command"] += ["--load-format", "dummy"]
    assert any("synthetic or simulated" in e for e in recipe_errors(dummy, group))


@pytest.mark.parametrize(
    "edit, error",
    [
        (lambda r: r["launch"]["command"].remove("${ACC_PORT}"), "${ACC_PORT} once"),
        (lambda r: r.update(gpus=4), "gpus must equal"),
        (lambda r: r["launch"]["command"].remove("--context-length"), "--context-length <tokens>"),
        (lambda r: r["runtime"].pop("suite_timeout_s"), "suite_timeout_s"),
        (lambda r: r["launch"]["command"].append("${E2E_PORT}"), "unknown placeholders"),
    ],
)
def test_recipe_rules(edit, error):
    group = glm_fp8()
    recipe = copy.deepcopy(load_recipe(group))
    edit(recipe)
    assert any(error in problem for problem in recipe_errors(recipe, group))


def test_flag_values_read_both_spellings_and_refuse_repeats():
    assert flag_value(["--tp", "8"], ("--tp",)) == "8"
    assert flag_value(["--tp=8"], ("--tp",)) == "8"
    assert flag_value(["x"], ("--tp",)) is None
    with pytest.raises(ConfigError):
        flag_value(["--tp", "8", "--tp-size", "8"], ("--tp", "--tp-size"))


def test_a_niah_length_needs_headroom_above_it_in_the_context():
    assert not niah_fits(131072, 131072)
    assert niah_fits(131072, 131072 + NIAH_HEADROOM)


@pytest.mark.parametrize(
    "edit, error",
    [
        (lambda c: c["reference"].update(repeats=1), "reference.repeats"),
        (lambda c: c["suites"]["niah"].update(lengths=[32768, 8192]), "ascending"),
        (lambda c: c["suites"]["gsm8k"]["dataset"].update(revision="main"), "40-hex revision"),
        (lambda c: c["client"]["lm_eval"].update(sha="v0.4"), "40-hex sha"),
        (lambda c: c["client"].update(packages=["nltk>=3.9"]), "name==version pins"),
        (lambda c: c["client"]["nltk_data"].update(sha="gh-pages"), "punkt_tab's sha256"),
        (lambda c: c["suites"].pop("niah"), "exactly gsm8k, niah"),
        (lambda c: c["models"]["glm52-fp8"].update(concurrency=[48]), "concurrency"),
    ],
)
def test_config_rules(tmp_path, edit, error):
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    edit(config)
    path = tmp_path / "accuracy.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ConfigError, match=error.replace(".", r"\.")):
        load_config(path)

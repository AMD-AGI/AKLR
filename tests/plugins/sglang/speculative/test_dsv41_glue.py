# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The SGLang knobs DeepSeek-V4.1-Flash's build turns on (dsv41_glue, sglang 0.5.23 and 1.0.0): its DSpark host-path folds and
its dense fp8 weights preshuffled for aiter's MXFP8 GEMM, each unless the server set it."""

import os
from types import SimpleNamespace

import pytest

from aklr.plugins.sglang import hook
from aklr.plugins.sglang.monokernels.deepseek_v41 import HF_CONFIG
from aklr.plugins.sglang.speculative import dsv41_glue

MODEL_INIT = {declared.target: declared.route for declared in hook.routes()}[
    "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__"
]
KNOB_GROUPS = {
    "preshuffle": (dsv41_glue.SGLANG_PRESHUFFLE_KNOB,),
    "dspark_folds": dsv41_glue.SGLANG_KNOBS,
}
KNOBS = [knob for knobs in KNOB_GROUPS.values() for knob in knobs]
FLASH = SimpleNamespace(**HF_CONFIG)
# DeepSeek-V4-Pro's width
OTHER_V4 = SimpleNamespace(**{**HF_CONFIG, "hidden_size": 7168})


@pytest.fixture(autouse=True)
def installs(monkeypatch):
    """Every knob unset, restored after the test, and the step glue's install stubbed: these tests build no model on
    a GPU and leave no glue installed. Yields the installs asked for."""
    for knob in KNOBS:
        monkeypatch.setenv(knob, "")
        monkeypatch.delenv(knob)
    calls = []
    monkeypatch.setattr(dsv41_glue, "install_glue", lambda: calls.append(True))
    yield calls


def build(config):
    built = []
    MODEL_INIT(lambda self, config, **kwargs: built.append(config), SimpleNamespace(), config)
    assert built == [config]


@pytest.mark.parametrize("group", KNOB_GROUPS)
def test_building_deepseek_v41_flash_turns_its_knobs_on(group):
    build(FLASH)
    assert all(os.environ[knob] == "1" for knob in KNOB_GROUPS[group])


@pytest.mark.parametrize("group", KNOB_GROUPS)
def test_a_knob_the_server_set_stays(monkeypatch, group):
    for knob in KNOB_GROUPS[group]:
        monkeypatch.setenv(knob, "0")
    build(FLASH)
    assert all(os.environ[knob] == "0" for knob in KNOB_GROUPS[group])


def test_building_deepseek_v41_flash_installs_the_glue(installs):
    build(FLASH)
    assert installs == [True]


def test_another_deepseek_v4_config_turns_no_knob_on_and_installs_no_glue(installs):
    build(OTHER_V4)
    assert not any(knob in os.environ for knob in KNOBS)
    assert installs == []

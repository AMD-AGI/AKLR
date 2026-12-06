# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The SGLang knobs DeepSeek-V4.1-Flash's build turns on (dsv41_glue, sglang 0.5.23): its DSpark host-path folds and
its dense fp8 weights preshuffled for aiter's MXFP8 GEMM, each unless the server set it or AKLR's switch is 0."""

import os
from types import SimpleNamespace

import pytest

from aklr.core.platform import env
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.monokernels.deepseek_v41 import HF_CONFIG
from aklr.plugins.sglang.speculative import dsv41_glue

MODEL_INIT = {declared.target: declared.route for declared in hook.routes()}[
    "sglang.srt.models.deepseek_v4.DeepseekV4ForCausalLM.__init__"
]
SWITCHES = {
    "AKLR_SGLANG_DSV41_MXFP8_PRESHUFFLE": (dsv41_glue.SGLANG_PRESHUFFLE_KNOB,),
    "AKLR_SGLANG_DSV41_DSPARK_FOLDS": dsv41_glue.SGLANG_KNOBS,
}
KNOBS = [knob for knobs in SWITCHES.values() for knob in knobs]
FLASH = SimpleNamespace(**HF_CONFIG)
# DeepSeek-V4-Pro's width
OTHER_V4 = SimpleNamespace(**{**HF_CONFIG, "hidden_size": 7168})


@pytest.fixture(autouse=True)
def knobs_unset(monkeypatch):
    """Every knob unset, restored after the test, and the step glue off: these tests build no model on a GPU."""
    for knob in KNOBS:
        monkeypatch.setenv(knob, "")
        monkeypatch.delenv(knob)
    monkeypatch.setenv("AKLR_SGLANG_DSV41_GLUE", "0")
    env.reset_cache()


def build(config):
    built = []
    MODEL_INIT(lambda self, config, **kwargs: built.append(config), SimpleNamespace(), config)
    assert built == [config]


@pytest.mark.parametrize("switch", SWITCHES, ids=["preshuffle", "dspark_folds"])
def test_building_deepseek_v41_flash_turns_its_knobs_on(switch):
    build(FLASH)
    assert all(os.environ[knob] == "1" for knob in SWITCHES[switch])


@pytest.mark.parametrize("switch", SWITCHES, ids=["preshuffle", "dspark_folds"])
def test_a_knob_the_server_set_stays(monkeypatch, switch):
    for knob in SWITCHES[switch]:
        monkeypatch.setenv(knob, "0")
    build(FLASH)
    assert all(os.environ[knob] == "0" for knob in SWITCHES[switch])


@pytest.mark.parametrize("switch", SWITCHES, ids=["preshuffle", "dspark_folds"])
def test_aklrs_switch_at_0_leaves_its_knobs_to_the_server(monkeypatch, switch):
    monkeypatch.setenv(switch, "0")
    env.reset_cache()
    build(FLASH)
    assert not any(knob in os.environ for knob in SWITCHES[switch])
    assert all(os.environ[knob] == "1" for other in SWITCHES if other != switch for knob in SWITCHES[other])


def test_another_deepseek_v4_config_turns_no_knob_on():
    build(OTHER_V4)
    assert not any(knob in os.environ for knob in KNOBS)

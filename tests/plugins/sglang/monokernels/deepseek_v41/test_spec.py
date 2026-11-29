# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4.1 spec's glue against the installed SGLang: what it calls of SGLang's is what SGLang takes."""

import importlib.metadata
import inspect

import pytest

from aklr.plugins.sglang import hook, monokernels

# the spec's modules build their kernels for the GPU they import on
pytestmark = pytest.mark.gfx950


@pytest.fixture
def spec():
    """The spec module, where its SGLang release is installed (it imports SGLang's monokernel interface)."""
    try:
        installed = hook.sglang_version()
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("sglang is not installed")
    _, versions = monokernels.SPECS["DeepseekV4ForCausalLM"]
    if not hook.sglang_version_matches(installed, versions):
        pytest.skip("the spec was not tested on the installed sglang")
    pytest.importorskip("flydsl")
    from aklr.plugins.sglang.monokernels.deepseek_v41 import spec

    return spec


def test_an_engram_write_of_a_routed_step_is_a_call_sglangs_engram_takes(spec):
    """SGLang 0.5.23 made the rows' input_ids a required keyword of Engram.forward: sgl-amd-mono's routed
    step, written before, fails on its first Engram layer."""
    from sglang.srt.layers.engram import Engram

    calls = []
    out = spec.engram_write(
        lambda *args, **kwargs: calls.append((args, kwargs)) or "written",
        "residual",
        "hash ids",
        "forward batch",
        "input ids",
    )
    assert out == "written"
    ((args, kwargs),) = calls
    bound = inspect.signature(Engram.forward).bind("engram", *args, **kwargs)
    assert bound.arguments["x"] == "residual"
    assert bound.arguments["hash_ids"] == "hash ids"
    assert bound.arguments["forward_batch"] == "forward batch"
    assert bound.arguments["input_ids"] == "input ids"


@pytest.mark.parametrize(
    ("value", "rows"),
    [(None, None), ("48", 48), ("24", 24), ("6", 6)],
    ids=["unset: the default", "the kernels' most", "four requests", "one request"],
)
def test_the_rows_a_target_step_is_routed_at_follow_the_switch(spec, monkeypatch, value, rows):
    if value is None:
        monkeypatch.delenv(spec.ENV_ROWS, raising=False)
        rows = spec.SERVED_ROWS
    else:
        monkeypatch.setenv(spec.ENV_ROWS, value)
    assert spec.served_rows() == rows
    assert 6 <= rows <= spec.MAX_ROWS


@pytest.mark.parametrize("value", ["0", "5", "49", "many"])
def test_rows_the_kernels_do_not_take_or_no_request_fits_are_refused(spec, monkeypatch, value):
    monkeypatch.setenv(spec.ENV_ROWS, value)
    with pytest.raises(ValueError, match="AKLR_DSV41_MONO_ROWS"):
        spec.served_rows()


def test_the_spec_routes_the_rows_of_the_switch_as_this_process_started_with(spec):
    assert spec.SPEC.widths("gfx950") == tuple(range(1, spec.served_rows() + 1))

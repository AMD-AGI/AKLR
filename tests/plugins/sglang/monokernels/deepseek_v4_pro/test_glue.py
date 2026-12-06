# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The DeepSeek-V4-Pro glue's common rules: a routed function, the verdict each piece takes at its first eager
call, the comparisons the verdicts use, and the switches."""

import re
import types
from pathlib import Path

import pytest
import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro import glue


def test_a_routed_function_gets_the_original_first():
    owner = types.SimpleNamespace(f=lambda a, b=0: a + b)
    glue.route(owner, "f", lambda orig, a, b=0: 10 * orig(a, b=b))
    assert owner.f(1, b=2) == 30


def test_the_verdict_is_taken_once_and_kept():
    calls = []
    assert glue.agreed("t_once", lambda: calls.append(1)) is True
    assert glue.agreed("t_once", lambda: calls.append(1) or "late") is True
    assert calls == [1]
    assert not glue.refused("t_once")


def test_a_reason_or_an_error_refuses_the_piece():
    assert glue.agreed("t_reason", lambda: "differs") is False
    assert glue.refused("t_reason")

    def broken():
        raise RuntimeError("does not build")

    assert glue.agreed("t_error", broken) is False
    assert glue.refused("t_error")


def test_no_verdict_is_not_a_refusal():
    assert not glue.refused("t_never")


def test_the_reference_code_reaching_the_piece_again_keeps_sglangs():
    inner = []

    def why():
        inner.append(glue.agreed("t_nested", lambda: "must not run"))
        return None

    assert glue.agreed("t_nested", why) is True
    assert inner == [None]


def test_differs_names_the_first_differing_part():
    a, b = torch.arange(4), torch.arange(4)
    assert glue.differs((a, (b, None)), (a.clone(), (b.clone(), None)), "x") is None
    assert glue.differs((a, b), (a, b + 1), "x") == "x[1] differs from SGLang's"
    assert glue.differs((a, None), (a, b), "x") == "x[1]: one is None"
    assert glue.differs(a, a.int(), "x") == "x differs from SGLang's"


def test_bf16_ulps_counts_in_units_of_the_reference():
    want = torch.tensor([1.0, -3.0, 0.25])
    assert glue.bf16_ulps(want, want) == 0.0
    one_up = want + want.abs() * 2**-7 / torch.tensor(
        [1.0, 2.0, 1.0]
    )  # 1 ulp: 2^-7 in [1, 2), 2^-6 in [2, 4)
    assert glue.bf16_ulps(one_up, want) == pytest.approx(1.0)


def test_the_pieces_act_only_inside_a_routed_step():
    batch = object()
    assert not glue.routed() and glue.step_batch() is None
    with glue.routed_step(batch):
        assert glue.routed() and glue.step_batch() is batch
    assert not glue.routed()


def test_every_kernel_the_glue_loads_ships_in_gfx950():
    sources = set()
    for path in (Path(glue.__file__).parent).glob("*.py"):
        sources |= set(re.findall(r'"([a-z0-9_]+\.(?:cuh|hip))"', path.read_text()))
        sources |= (
            {f"compress_c{r}.cuh" for r in (4, 128)} if "compress_c{ratio}.cuh" in path.read_text() else set()
        )
    assert sources
    assert sources <= {p.name for p in glue.GFX950.iterdir()}

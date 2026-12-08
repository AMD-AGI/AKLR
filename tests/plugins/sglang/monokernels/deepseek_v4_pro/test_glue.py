# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""The V4-Pro glue's start-up check: each piece's verdict, taken once at its first eager call, keeps SGLang's
code unless the piece agrees with it."""

import re
import sys
from pathlib import Path
from types import ModuleType

import torch

from aklr.plugins.sglang.monokernels.deepseek_v4_pro import glue
from aklr.plugins.sglang.monokernels.deepseek_v4_pro.glue import hc_head


def test_a_piece_stays_on_only_if_its_first_check_agrees():
    assert glue.agreed("t_ok", lambda: None) is True
    assert glue.agreed("t_ok", lambda: "a later difference is not checked") is True
    assert glue.agreed("t_differs", lambda: "differs") is False

    def broken():
        raise RuntimeError("does not build")

    assert glue.agreed("t_broken", broken) is False
    assert [glue.refused(n) for n in ("t_ok", "t_differs", "t_broken")] == [False, True, True]


def test_sglang_s_code_run_by_the_check_runs_as_sglang_s():
    inner = []
    assert (
        glue.agreed("t_nested", lambda: inner.append(glue.agreed("t_nested", lambda: "must not run"))) is True
    )
    assert inner == [None]


def test_the_comparisons():
    a = torch.arange(4)
    assert glue.differs((a, None), (a.clone(), None), "x") is None
    assert glue.differs((a, a), (a, a + 1), "x") == "x[1] differs from SGLang's"
    want = torch.tensor([1.0, -3.0])
    assert glue.bf16_ulps(want + torch.tensor([2**-7, 0.0]), want) == 1.0


def test_the_head_mixer_takes_sglang_s_eps_outside_sqrt(monkeypatch):
    # SGLang 1.0.0's fused_hc_head; outside a routed step the glue hands every call to it
    calls = []

    def fused_hc_head(x, hc_fn, hc_scale, hc_base, norm_eps, hc_eps, eps_outside_sqrt=False):
        calls.append(eps_outside_sqrt)
        return "sglang"

    package = "sglang.kernels.ops.layernorm"
    mhc_head = ModuleType(f"{package}.mhc_head")
    mhc_head.fused_hc_head = fused_hc_head
    parts = package.split(".")
    for depth in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:depth]), ModuleType(".".join(parts[:depth])))
    monkeypatch.setattr(sys.modules[package], "mhc_head", mhc_head, raising=False)
    monkeypatch.setitem(sys.modules, mhc_head.__name__, mhc_head)

    hc_head.install()
    x = torch.zeros(1, 4, 8)
    eps = dict(norm_eps=1e-6, hc_eps=1e-6)
    assert mhc_head.fused_hc_head(x, None, None, None, **eps, eps_outside_sqrt=True) == "sglang"
    assert mhc_head.fused_hc_head(x, None, None, None, 1e-6, 1e-6) == "sglang"
    assert calls == [True, False]


def test_every_kernel_the_glue_loads_ships():
    sources = set()
    for path in Path(glue.__file__).parent.glob("*.py"):
        text = path.read_text()
        sources |= set(re.findall(r'"([a-z0-9_]+\.(?:cuh|hip))"', text))
        if "compress_c{ratio}.cuh" in text:
            sources |= {"compress_c4.cuh", "compress_c128.cuh"}
    assert sources and sources <= {p.name for p in glue.GFX950.iterdir()}

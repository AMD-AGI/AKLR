# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The shape pass's call recorder (recorder/sitecustomize.py) in a process of its own, CPU only: what it keeps of a
router's calls, as op_census reads them."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "scripts"))

from op_census import problems  # noqa: E402
from problem_setting import capture  # noqa: E402

ROUTER = """
import dataclasses
import torch

@dataclasses.dataclass
class Config:
    top_k: int
    correction_bias: torch.Tensor | None

def select_experts(hidden_states, router_logits, config):
    return router_logits.topk(config.top_k)
"""
SERVE = """
import inspect, os, pathlib, torch, router
assert list(inspect.signature(router.select_experts).parameters) == ["hidden_states", "router_logits", "config"]
assert "topk(config.top_k)" in inspect.getsource(router.select_experts)
config = router.Config(top_k=2, correction_bias=torch.zeros(6))
router.select_experts(torch.ones(5, 4), torch.ones(5, 6), config)  # the start's dummy batch, before the armed file
pathlib.Path(os.environ["PS_CALLS_ARMED"]).touch()
for rows in (3, 3, 3, 7):
    hidden = torch.ones(rows, 4)
    hidden.is_shuffled, hidden.owner = True, object()  # a mark its owner set, and an attribute that is no plain value
    router.select_experts(hidden, torch.ones(rows, 6), config)
"""


def test_rank_0s_calls_after_the_armed_file_are_kept_by_rows_with_their_config_fields(tmp_path):
    (tmp_path / "router.py").write_text(ROUTER)
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(capture.RECORDER), str(tmp_path)]),
        "PS_CALLS": "router:select_experts",
        "PS_CALLS_OUT": str(tmp_path / "calls"),
        "PS_CALLS_ARMED": str(tmp_path / "armed"),
        "PS_CALLS_PER_ROWS": "2",
    }
    subprocess.run([sys.executable, "-c", SERVE], env=env, cwd=tmp_path, check=True)
    calls = problems.load_calls([str(tmp_path / "calls")])["select_experts"]
    assert {rows: len(c) for rows, c in calls.items()} == {3: 2, 7: 1}
    args = calls[7][0]["args"]
    assert args["hidden_states"]["shape"] == [7, 4] and args["router_logits"]["shape"] == [7, 6]
    assert args["hidden_states"]["attrs"] == {"is_shuffled": True} and args["router_logits"]["attrs"] == {}
    assert args["config.top_k"] == 2 and args["config.correction_bias"]["dtype"] == "float32"
    assert calls[7][0]["site"][0].endswith(" <module>")

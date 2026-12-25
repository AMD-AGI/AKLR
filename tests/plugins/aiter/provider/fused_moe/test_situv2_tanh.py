# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""SiTUv2's two tanh forms: the kernel of 25 to 144 rows takes the one with the small-argument series for large betas,
where (1 - e) / (1 + e) rounds x / beta away."""

import ast
import json
from pathlib import Path

import pytest

_FOLDER = Path(__file__).resolve().parents[5] / (
    "aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
    "fused_moe_situv2_act_quant8_gate_up_interleaved_model_dim3584_n_experts896_topk16_inter_dim384"
)
_WANTED = {"SITU_PLAIN_TANH_MAX", "uses_series_tanh"}


def _selection_rule():
    """``uses_series_tanh`` as the one schema that declares it does, read from the source: no kernel is imported."""
    rules = []
    for path in _FOLDER.glob("*.json"):
        for source in json.loads(path.read_text())["kernel"]["sources"]:
            body = [
                node
                for node in ast.parse(source["content"]).body
                if (isinstance(node, ast.FunctionDef) and node.name in _WANTED)
                or (isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) in _WANTED)
            ]
            if len(body) == len(_WANTED):
                assert "uses_series_tanh(_situ_beta_val, _situ_linear_beta_val)" in source["content"]
                namespace = {}
                exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
                rules.append(namespace["uses_series_tanh"])
    (rule,) = rules
    return rule


@pytest.mark.parametrize(
    ("beta", "linear_beta", "series"),
    [
        (4.0, 25.0, False),
        (128.0, 128.0, False),
        (129.0, 25.0, True),
        (4.0, 129.0, True),
        (2.0**30, 2.0**30, True),
    ],
)
def test_large_saturations_take_the_form_with_the_small_argument_series(beta, linear_beta, series):
    assert _selection_rule()(beta, linear_beta) is series


def _sources():
    """The kernel sources of the schema that declares the selection rule, joined by file name."""
    for path in _FOLDER.glob("*.json"):
        sources = {
            source["path"]: source["content"] for source in json.loads(path.read_text())["kernel"]["sources"]
        }
        if "def uses_series_tanh(" in sources.get("moe_kernels.py", ""):
            return sources
    raise AssertionError("no schema declares uses_series_tanh")


def test_the_rules_answer_reaches_the_compiled_tanh():
    """The launcher hands a yes to stage 1's compiler, the compilers pass it on, and tanh returns the series under it."""
    sources = _sources()
    launcher = sources["moe_kernels.py"]
    assert 'if series:\n            compile_kwargs["series_tanh"] = True' in launcher
    assert "series_tanh=series_tanh," in launcher
    assert "series_tanh=series_tanh," in sources["mixed_moe_gemm_2stage.py"]
    tanh = sources["mixed_moe_gemm_2stage_common.py"]
    assert "if not series_tanh:\n                        return plain" in tanh
    assert "return small.select(series, plain)" in tanh

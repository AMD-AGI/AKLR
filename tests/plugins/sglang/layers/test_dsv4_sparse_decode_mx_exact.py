# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""dsv4_sparse_decode@1.0: the scaled-MFMA Q.K (kernel.py _MX_QK_ROWS) reads raw K bytes and scales that sparse_mla.py
stages only on its EXACT gather. Caches over 2 GiB (the decode engine's) take no buffer loads, so EXACT has to admit
MX_QK programs without them; otherwise those rows contract Q against LDS never written (output SQNR ~5 dB)."""

import ast
import json
import pathlib
import re

import pytest

OP = pathlib.Path(__file__).parents[4] / "aklr/plugins/sglang/layers/sparse_mla/impls/triton"
SCHEMAS = sorted(OP.glob("dsv4_sparse_decode_*/*.json"))


def mx_rows(kernel_source):
    node = next(
        n
        for n in ast.parse(kernel_source).body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_MX_QK_ROWS" for t in n.targets)
    )
    return eval(
        compile(ast.Expression(node.value), "kernel.py", "eval"), {"frozenset": frozenset}
    )  # literal only


def exact_condition(sparse_mla_source):
    match = re.search(r"\n        EXACT = \((.*?)\n        \)\n", sparse_mla_source, re.S)
    assert match, "Fmt's EXACT condition not found"
    return match[1]


def test_schemas_found():
    # 64 heads with and without the inverse RoPE, at the decode engine's compressed page sizes 128 and 256;
    # 16 heads (TP4) without it, at 128
    assert len(SCHEMAS) == 5


@pytest.mark.parametrize("path", SCHEMAS, ids=lambda p: p.parent.name)
def test_mx_rows_get_the_exact_gather_without_buffer_loads(path):
    sources = {s["path"]: s["content"] for s in json.loads(path.read_text())["kernel"]["sources"]}
    if not mx_rows(sources["kernel.py"]):
        pytest.skip("no MX_QK rows")
    cond = exact_condition(sources["sparse_mla.py"])
    # a kernel may admit other programs besides (the 16-head ones)
    assert re.search(r"^\s*and \(USE_BUFFER_LOAD or cfg\.MX_QK\.value(?: or [^()\n]+)?\)$", cond, re.M)
    assert not re.search(r"^\s*and USE_BUFFER_LOAD\s*$", cond, re.M)

# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The TLX rule of a tlx campaign, read statically with AKLR's audit reachability: the entry must reach a TLX kernel,
helper modules included, and call no library compute."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("aklr.core.validation.validators.audit._validator")

from kernelforge.utils.tlx_rule import tlx_rule_violation  # noqa: E402

HEAD = '"""A GEMM."""\n\nimport torch\nimport triton\nimport triton.language as tl\n'
TLX_IMPORT = "import triton.language.extra.tlx as tlx\n"
TLX_KERNEL = (
    "\n\n@triton.jit(do_not_specialize=['M'])\ndef _gemm(a, M, BLOCK: tl.constexpr):\n"
    "    bufs = tlx.local_alloc((BLOCK, BLOCK), tl.bfloat16, 2)\n    tl.store(a, tlx.local_load(bufs))\n"
)
PLAIN_KERNEL = "\n\n@triton.jit\ndef _gemm(a, M, BLOCK: tl.constexpr):\n    tl.store(a, tl.zeros((BLOCK,), tl.float32))\n"
ENTRY = "\n\ndef run(*, a, b, out):\n    _gemm[(1,)](out, a.shape[0], BLOCK=64)\n"


def _task(tmp_path: Path, files: dict[str, str], entry_point: str | None = "kernel.py::run") -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name, text in files.items():
        (workspace / name).write_text(text)
    if entry_point:
        (tmp_path / "schema.json").write_text(json.dumps({"kernel": {"entry_point": entry_point}}))
    return workspace


def test_a_tlx_kernel_that_the_entry_launches_keeps_the_rule(tmp_path: Path):
    assert tlx_rule_violation(_task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY})) == ""


def test_a_plain_triton_kernel_breaks_the_rule_and_the_reason_names_it(tmp_path: Path):
    reason = tlx_rule_violation(_task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + PLAIN_KERNEL + ENTRY}))
    assert reason.startswith("TLX rule: kernel.py::run reaches no TLX kernel (its @triton.jit kernels: _gemm)")
    assert "is not kept" in reason


def test_a_tlx_kernel_in_a_helper_module_keeps_the_rule(tmp_path: Path):
    helper = HEAD + TLX_IMPORT + TLX_KERNEL + "\n\ndef launch(out, m):\n    _gemm[(1,)](out, m, BLOCK=64)\n"
    kernel = HEAD + "from .gemm_helper import launch\n\n\ndef run(*, a, b, out):\n    launch(out, a.shape[0])\n"
    assert tlx_rule_violation(_task(tmp_path, {"kernel.py": kernel, "gemm_helper.py": helper})) == ""


def test_a_tlx_kernel_that_the_entry_does_not_reach_breaks_the_rule(tmp_path: Path):
    unused = TLX_KERNEL.replace("_gemm", "_unused")
    kernel = HEAD + TLX_IMPORT + unused + PLAIN_KERNEL + ENTRY
    assert "reaches no TLX kernel (its @triton.jit kernels: _gemm)" in tlx_rule_violation(
        _task(tmp_path, {"kernel.py": kernel})
    )


def test_a_tlx_helper_that_a_plain_kernel_calls_keeps_the_rule(tmp_path: Path):
    helper = "\n\n@triton.jit\ndef _load(bufs):\n    return tlx.local_load(bufs)\n"
    kernel = HEAD + TLX_IMPORT + helper + PLAIN_KERNEL.replace("tl.store(a, ", "tl.store(a, _load(a) + ") + ENTRY
    assert tlx_rule_violation(_task(tmp_path, {"kernel.py": kernel})) == ""


@pytest.mark.parametrize(
    ("call", "named"),
    [
        ("out.copy_(torch.matmul(a, b.t()))", "torch.matmul at kernel.py:"),
        ("out.copy_(a @ b.t())", "the @ operator at kernel.py:"),
        ("out.copy_(a.mm(b.t()))", ".mm() at kernel.py:"),
        ("out.copy_(F.linear(a, b))", "torch.nn.functional.linear at kernel.py:"),
        ("out.copy_(aiter.gemm_a16w16(a, b))", "aiter.gemm_a16w16 at kernel.py:"),
    ],
)
def test_library_compute_on_the_entry_path_breaks_the_rule(tmp_path: Path, call: str, named: str):
    head = HEAD + "import aiter\nimport torch.nn.functional as F\n" + TLX_IMPORT
    kernel = head + TLX_KERNEL + ENTRY + f"    {call}\n"
    reason = tlx_rule_violation(_task(tmp_path, {"kernel.py": kernel}))
    assert "kernel.py::run calls library compute: " in reason and named in reason
    assert "reaches no TLX kernel" not in reason


def test_library_compute_in_a_helper_module_breaks_the_rule(tmp_path: Path):
    helper = HEAD + "\n\ndef small(a, b, out):\n    torch.mm(a, b.t(), out=out)\n"
    kernel = HEAD + TLX_IMPORT + "from . import gemm_helper\n" + TLX_KERNEL + ENTRY + "    gemm_helper.small(a, b, out)\n"
    reason = tlx_rule_violation(_task(tmp_path, {"kernel.py": kernel, "gemm_helper.py": helper}))
    assert "torch.mm at gemm_helper.py:" in reason


def test_pytorch_glue_keeps_the_rule(tmp_path: Path):
    glue = (
        "    c = torch.empty((a.shape[0], 64), dtype=torch.float32, device=a.device)\n"
        "    out.copy_(c.view(-1, 64).to(out.dtype).reshape(out.shape).contiguous())\n"
    )
    assert tlx_rule_violation(_task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY + glue})) == ""


def test_without_a_schema_the_public_functions_are_the_entry(tmp_path: Path):
    workspace = _task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + PLAIN_KERNEL + ENTRY}, entry_point=None)
    assert "the public functions of kernel.py reaches no TLX kernel" in tlx_rule_violation(workspace)

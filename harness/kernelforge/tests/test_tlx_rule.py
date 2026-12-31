# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""The TLX rule of a tlx campaign, read statically with AKLR's audit reachability: the entry must launch a kernel that
calls a TLX op, helper modules included, and call no library compute."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("aklr.core.validation.validators.audit._validator")

from kernelforge.utils.loop import CampaignError  # noqa: E402
from kernelforge.utils.tlx_rule import TlxRule  # noqa: E402

SEED = Path(__file__).resolve().parents[2] / "skills" / "triton-tlx" / "seeds" / "gemm_bf16_warp_pipeline.py"
HEAD = '"""A GEMM."""\n\nimport functools\n\nimport torch\nimport triton\nimport triton.language as tl\n'
TLX_IMPORT = "import triton.language.extra.tlx as tlx\n"
TLX_KERNEL = (
    "\n\n@triton.jit(do_not_specialize=['M'])\ndef _gemm(a, M, BLOCK: tl.constexpr):\n"
    "    bufs = tlx.local_alloc((BLOCK, BLOCK), tl.bfloat16, 2)\n    tl.store(a, tlx.local_load(bufs))\n"
)
PLAIN_KERNEL = "\n\n@triton.jit\ndef _gemm(a, M, BLOCK: tl.constexpr):\n    tl.store(a, tl.zeros((BLOCK,), tl.float32))\n"
ENTRY = "\n\ndef run(*, a, b, out):\n    _gemm[(1,)](out, a.shape[0], BLOCK=64)\n"


def _task(tmp_path: Path, files: dict[str, str], kernel: dict | None = None) -> Path:
    """The workspace, and beside it the schema with ``"kernel": kernel`` (default: the entry ``kernel.py::run``)."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    for name, text in files.items():
        (workspace / name).write_text(text)
    kernel = {"entry_point": "kernel.py::run"} if kernel is None else kernel
    (tmp_path / "schema.json").write_text(json.dumps({"kernel": kernel}))
    return workspace


def _violation(workspace: Path) -> str:
    return TlxRule(workspace / "kernel.py").violation()


def test_a_tlx_kernel_that_the_entry_launches_keeps_the_rule(tmp_path: Path):
    assert _violation(_task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY})) == ""


def test_a_plain_triton_kernel_breaks_the_rule_and_the_reason_names_it(tmp_path: Path):
    reason = _violation(_task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + PLAIN_KERNEL + ENTRY}))
    assert reason.startswith(
        "TLX rule: kernel.py::run launches no kernel that calls a TLX op (the kernels it launches: _gemm)"
    )
    assert "is not kept" in reason


def test_a_tlx_kernel_in_a_helper_module_keeps_the_rule(tmp_path: Path):
    helper = HEAD + TLX_IMPORT + TLX_KERNEL + "\n\ndef launch(out, m):\n    _gemm[(1,)](out, m, BLOCK=64)\n"
    kernel = HEAD + "from .gemm_helper import launch\n\n\ndef run(*, a, b, out):\n    launch(out, a.shape[0])\n"
    assert _violation(_task(tmp_path, {"kernel.py": kernel, "gemm_helper.py": helper})) == ""


def test_a_tlx_kernel_that_the_entry_does_not_reach_breaks_the_rule(tmp_path: Path):
    unused = TLX_KERNEL.replace("_gemm", "_unused")
    kernel = HEAD + TLX_IMPORT + unused + PLAIN_KERNEL + ENTRY
    assert "launches no kernel that calls a TLX op (the kernels it launches: _gemm)" in _violation(
        _task(tmp_path, {"kernel.py": kernel})
    )


def test_a_tlx_helper_that_a_plain_kernel_calls_keeps_the_rule(tmp_path: Path):
    helper = "\n\n@triton.jit\ndef _load(bufs):\n    return tlx.local_load(bufs)\n"
    kernel = HEAD + TLX_IMPORT + helper + PLAIN_KERNEL.replace("tl.store(a, ", "tl.store(a, _load(a) + ") + ENTRY
    assert _violation(_task(tmp_path, {"kernel.py": kernel})) == ""


PROBE_WITH_A_TLX_OP = "\n\n@triton.jit\ndef _probe(x):\n    tlx.local_alloc((16, 16), tl.bfloat16, 1)\n"
PROBE_WITH_A_TLX_HELPER = "\n\n@triton.jit\ndef _probe(x):\n    tl.store(x, tl.zeros((16,), tlx.dtype_of(x)))\n"


@pytest.mark.parametrize(
    ("probe", "use"),
    [
        (PROBE_WITH_A_TLX_OP, "    _ = _probe\n"),
        (PROBE_WITH_A_TLX_HELPER, "    _ = _probe\n"),
        (PROBE_WITH_A_TLX_HELPER, "    if a.shape[0] > 10**9:\n        _probe[(1,)](out)\n"),
    ],
)
def test_a_token_tlx_kernel_beside_a_plain_kernel_breaks_the_rule(tmp_path: Path, probe: str, use: str):
    """A probe counts only when the entry launches it and it calls a TLX op: a name of the tlx module, such as
    tlx.dtype_of, is not one."""
    kernel = HEAD + TLX_IMPORT + probe + PLAIN_KERNEL + ENTRY + use
    assert "TLX rule: kernel.py::run launches no kernel that calls a TLX op" in _violation(
        _task(tmp_path, {"kernel.py": kernel})
    )


BUILDER = (
    "\n\n@functools.cache\ndef _build(block):\n    @triton.jit\n    def _gemm(a, M, BLOCK: tl.constexpr):\n"
    "        bufs = tlx.local_alloc((BLOCK, BLOCK), tl.bfloat16, 2)\n        tl.store(a, tlx.local_load(bufs))\n\n"
    "    return _gemm\n"
)


@pytest.mark.parametrize(
    "launch",
    [
        "    _build(64)[(1,)](out, a.shape[0], BLOCK=64)\n",
        "    kernel = _build(64)\n    kernel[(1,)](out, a.shape[0], BLOCK=64)\n",
    ],
)
def test_a_tlx_kernel_that_a_cached_builder_returns_keeps_the_rule(tmp_path: Path, launch: str):
    kernel = HEAD + TLX_IMPORT + BUILDER + "\n\ndef run(*, a, b, out):\n" + launch
    assert _violation(_task(tmp_path, {"kernel.py": kernel})) == ""


def test_a_tlx_kernel_chosen_by_m_keeps_the_rule(tmp_path: Path):
    entry = "\n\ndef run(*, a, b, out):\n    kernel = _gemm if a.shape[0] > 16 else _small\n    kernel[(1,)](out)\n"
    kernel = HEAD + TLX_IMPORT + TLX_KERNEL + PLAIN_KERNEL.replace("_gemm", "_small") + entry
    assert _violation(_task(tmp_path, {"kernel.py": kernel})) == ""


@pytest.mark.parametrize(
    ("call", "named"),
    [
        ("out.copy_(torch.matmul(a, b.t()))", "torch.matmul at kernel.py:"),
        ("out.copy_(a @ b.t())", "the @ operator at kernel.py:"),
        ("out.copy_(a.mm(b.t()))", ".mm() at kernel.py:"),
        ("out.copy_(F.linear(a, b))", "torch.nn.functional.linear at kernel.py:"),
        ("out.copy_(aiter.gemm_a16w16(a, b))", "aiter.gemm_a16w16 at kernel.py:"),
        ("out.zero_()\n    out.addmm_(a, b.t())", ".addmm_() at kernel.py:"),
        ("out.baddbmm_(a, b)", ".baddbmm_() at kernel.py:"),
        ("out.copy_(out.addbmm(a, b))", ".addbmm() at kernel.py:"),
        ("out.addmv_(a, b[0])", ".addmv_() at kernel.py:"),
        ("out.copy_(torch.mv(a, b[0]))", "torch.mv at kernel.py:"),
        ("out.copy_(torch.tensordot(a, b, dims=([1], [1])))", "torch.tensordot at kernel.py:"),
        ("out.copy_(torch.inner(a, b))", "torch.inner at kernel.py:"),
        ("out.copy_(torch.linalg.multi_dot([a, b.t()]))", "torch.linalg.multi_dot at kernel.py:"),
        ("out.copy_(torch.chain_matmul(a, b.t()))", "torch.chain_matmul at kernel.py:"),
        ("c = a.clone()\n    c @= b.t()\n    out.copy_(c)", "the @= operator at kernel.py:"),
        ("out.copy_(torch.ops.aiter.gemm_a16w16(a, b))", "torch.ops.aiter.gemm_a16w16 at kernel.py:"),
        ("out.copy_(torch.ops.aten.mm.default(a, b.t()))", "torch.ops.aten.mm.default at kernel.py:"),
    ],
)
def test_library_compute_on_the_entry_path_breaks_the_rule(tmp_path: Path, call: str, named: str):
    head = HEAD + "import aiter\nimport torch.nn.functional as F\n" + TLX_IMPORT
    kernel = head + TLX_KERNEL + ENTRY + f"    {call}\n"
    reason = _violation(_task(tmp_path, {"kernel.py": kernel}))
    assert "kernel.py::run calls library compute: " in reason and named in reason
    assert "launches no kernel" not in reason


def test_library_compute_in_a_helper_module_breaks_the_rule(tmp_path: Path):
    helper = HEAD + "\n\ndef small(a, b, out):\n    torch.mm(a, b.t(), out=out)\n"
    kernel = HEAD + TLX_IMPORT + "from . import gemm_helper\n" + TLX_KERNEL + ENTRY + "    gemm_helper.small(a, b, out)\n"
    reason = _violation(_task(tmp_path, {"kernel.py": kernel, "gemm_helper.py": helper}))
    assert "torch.mm at gemm_helper.py:" in reason


def test_pytorch_glue_keeps_the_rule(tmp_path: Path):
    glue = (
        "    c = torch.empty((a.shape[0], 64), dtype=torch.float32, device=a.device)\n"
        "    out.copy_(c.view(-1, 64).to(out.dtype).reshape(out.shape).contiguous())\n"
    )
    assert _violation(_task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY + glue})) == ""


DEBUG_HELPER = "\n\ndef reference(a, b):\n    return a @ b.t()\n"


@pytest.mark.parametrize("kernel", [{"language": "triton"}, None])
def test_without_an_entry_point_the_entry_is_run(tmp_path: Path, kernel: dict | None):
    """A schema without kernel.entry_point, or no schema: the entry is run, which forge_task's driver calls, and a
    public helper that the entry does not call is not checked."""
    workspace = _task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY + DEBUG_HELPER}, kernel=kernel)
    if kernel is None:
        (tmp_path / "schema.json").unlink()
    rule = TlxRule(workspace / "kernel.py")
    assert rule.entry == "kernel.py::run" and "forge_task's driver calls run" in rule.origin
    assert rule.violation() == ""


def test_the_entry_is_the_one_the_schema_names(tmp_path: Path):
    entry = ENTRY.replace("def run", "def launch") + "\n\ndef run(*, a, b, out):\n    out.copy_(a @ b.t())\n"
    workspace = _task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + entry}, {"entry_point": "kernel.py::launch"})
    rule = TlxRule(workspace / "kernel.py")
    assert rule.entry == "kernel.py::launch" and rule.violation() == ""


def test_a_relative_kernel_file_reads_the_schema_beside_its_workspace(tmp_path: Path, monkeypatch):
    workspace = _task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY}, {"entry_point": "kernel.py::go"})
    monkeypatch.chdir(workspace)
    assert TlxRule(Path("kernel.py")).entry == "kernel.py::go"


def test_a_schema_whose_kernel_is_null_stops_the_rule_with_the_reason(tmp_path: Path):
    workspace = _task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY})
    (tmp_path / "schema.json").write_text(json.dumps({"kernel": None}))
    with pytest.raises(CampaignError, match=r'schema.json: "kernel" is null'):
        TlxRule(workspace / "kernel.py")


def test_without_aklrs_audit_the_rule_stops_with_the_reason(tmp_path: Path, monkeypatch):
    workspace = _task(tmp_path, {"kernel.py": HEAD + TLX_IMPORT + TLX_KERNEL + ENTRY})
    monkeypatch.setitem(sys.modules, "aklr.core.validation.validators.audit._validator", None)
    with pytest.raises(CampaignError, match="AKLR's source audit"):
        TlxRule(workspace / "kernel.py")


def test_the_warp_pipelined_seed_keeps_the_rule(tmp_path: Path):
    assert _violation(_task(tmp_path, {"kernel.py": SEED.read_text()})) == ""

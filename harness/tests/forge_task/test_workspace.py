# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What a task directory holds before KernelForge sees it, and which schema it is built from."""

from __future__ import annotations

import re
import runpy
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
from fake_aklr import CASES, SCHEMA_NAME, install_aklr, schema_payload, write_schema
from forge_task import workspace
from forge_task.schema import SchemaError, find, load, scored_case_ids

SEED = Path(__file__).resolve().parents[2] / "skills" / "triton-tlx" / "seeds" / "gemm_bf16_warp_pipeline.py"
KERNEL = '"""Start."""\n\nimport torch\n\n\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n    torch.matmul(a, b.t(), out=out)\n'


def _materialize(
    aklr_root: Path,
    tmp_path: Path,
    kernel: str = KERNEL,
    anchor: str = "baseline",
    scored: tuple[str, ...] = (),
) -> workspace.Run:
    return workspace.materialize(
        load(find(aklr_root, SCHEMA_NAME)),
        tmp_path / "run",
        aklr_root=aklr_root,
        language="flydsl",
        starting_kernel={"kernel.py": kernel},
        anchor=anchor,
        scored=scored,
    )


def _tracked(run: workspace.Run) -> list[str]:
    return sorted(
        subprocess.run(
            ["git", "-C", str(run.workspace), "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
    )


def test_what_the_driver_writes_lives_outside_the_workspace(aklr_root: Path, tmp_path: Path):
    """The driver writes AKLR's reports on every measurement; inside the workspace KernelForge's guard reads
    that as tampering."""
    run = _materialize(aklr_root, tmp_path)
    assert run.schema_json.is_file()
    assert run.workspace not in run.schema_json.parents
    assert run.workspace not in run.validate_dir.parents


def test_the_first_commit_holds_the_whole_task(aklr_root: Path, tmp_path: Path):
    run = _materialize(aklr_root, tmp_path)
    workspace.commit(run)
    assert _tracked(run) == [".gitignore", "driver.py", "kernel.py", "program.md"]


def test_a_stop_file_is_not_a_change_to_the_workspace(aklr_root: Path, tmp_path: Path):
    """KernelForge stops at its next round when `.stop` appears; an untracked file would make its workspace
    guard refuse the rounds after."""
    run = _materialize(aklr_root, tmp_path)
    workspace.commit(run)
    (run.workspace / ".stop").touch()
    status = subprocess.run(
        ["git", "-C", str(run.workspace), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert status.stdout == ""


def test_templates_carry_no_unfilled_placeholder(aklr_root: Path, tmp_path: Path):
    run = _materialize(aklr_root, tmp_path)
    for path in (run.driver, run.program_md):
        assert not re.search(r"@[A-Z_]+@", path.read_text(encoding="utf-8")), path


def test_the_brief_states_the_operator_and_points_at_aklrs_rules(aklr_root: Path, tmp_path: Path):
    """The implementer learns what the operator computes from the brief, not by reading the driver."""
    run = _materialize(aklr_root, tmp_path)
    brief = run.program_md.read_text(encoding="utf-8")
    assert "`gemm`: 16-bit gemm." in brief
    assert '`{"trans_b": true, "has_bias": false}`' in brief
    assert "Inputs: `a`, `b`. Outputs: `out`." in brief
    assert str(run.schema_json) in brief
    assert all(f"`{case_id}`" in brief for case_id in CASES)
    assert f"{aklr_root}/aklr/plugins/aiter/README.md" in brief
    assert "bitwise" in brief
    assert "faster than the baseline on average" in brief
    assert f"python {aklr_root}/harness/scripts/kernel_book/advise.py {run.schema_json}" in brief
    assert "nearest whole kernel written in flydsl" in brief


def test_the_start_anchor_is_said_in_the_brief(aklr_root: Path, tmp_path: Path):
    run = _materialize(aklr_root, tmp_path, anchor="start")
    assert "not faster than AKLR's baseline" in run.program_md.read_text(encoding="utf-8")


def test_the_brief_marks_the_scored_workloads_and_keeps_every_one(aklr_root: Path, tmp_path: Path):
    brief = _materialize(aklr_root, tmp_path, scored=("m=16",)).program_md.read_text(encoding="utf-8")
    assert "| `m=8` | 8 | no |" in brief and "| `m=16` | 16 | yes |" in brief
    assert "only the workloads marked scored" in brief
    every = _materialize(aklr_root, tmp_path / "every").program_md.read_text(encoding="utf-8")
    assert "| `m=8` | 8 |\n" in every and "marked scored" not in every


def test_points_name_the_schemas_workloads_by_their_case_ids(aklr_root: Path):
    schema = load(find(aklr_root, SCHEMA_NAME))
    assert scored_case_ids(schema.workloads, [{"m": 16}]) == ("m=16",)
    for points in ([{"m": 3}], [{"m": 16.0}], [{"m": True}]):
        with pytest.raises(SchemaError, match="no workload for"):
            scored_case_ids(schema.workloads, points)


@pytest.mark.parametrize(
    ("rank", "statement"),
    [(2, "torch.matmul(a, b.t()"), (3, "torch.bmm(a, b.transpose(1, 2)")],
)
def test_a_gemm_schema_starts_from_torch_with_its_contracts_call_keys(tmp_path: Path, rank, statement):
    root = install_aklr(tmp_path / "aklr")
    schema = load(write_schema(root, schema_payload(rank=rank)))
    (kernel,) = workspace.builtin_starting_kernel(schema, root).values()
    assert "def run(*, a, b, trans_b, bias, out_dtype, out):" in kernel
    assert statement in kernel
    compile(kernel, "kernel.py", "exec")


def test_a_starting_kernel_takes_the_schemas_call_keys_not_every_api_param(tmp_path: Path):
    # AKLR's builder binds the entry with the narrowed schema's kernel_call_keys only.
    root = install_aklr(tmp_path / "aklr")
    payload = schema_payload()
    payload["inputs"]["mask"] = {"shape": ["m"], "dtype": "bool", "present_when": "has_mask"}
    (kernel,) = workspace.builtin_starting_kernel(load(write_schema(root, payload)), root).values()
    assert "def run(*, a, b, trans_b, bias, out_dtype, out):" in kernel


def test_a_non_gemm_op_has_no_built_in_starting_kernel(tmp_path: Path):
    root = install_aklr(tmp_path / "aklr")
    schema = load(write_schema(root, schema_payload("mla_demo", op_type="mla")))
    with pytest.raises(workspace.StartingKernelError, match="--starting-kernel"):
        workspace.builtin_starting_kernel(schema, root)


def test_a_scaled_gemm_has_no_built_in_starting_kernel(tmp_path: Path):
    root = install_aklr(tmp_path / "aklr")
    payload = schema_payload()
    payload["inputs"]["a_scale"] = {"shape": ["m", 1], "dtype": "float32"}
    payload["inputs"]["b_scale"] = {"shape": [1, 1], "dtype": "float32"}
    with pytest.raises(workspace.StartingKernelError, match="--starting-kernel"):
        workspace.builtin_starting_kernel(load(write_schema(root, payload)), root)


def test_a_starting_kernel_aklr_passes_is_kept(aklr_root: Path, tmp_path: Path):
    workspace.check_starting_kernel(_materialize(aklr_root, tmp_path))


def test_a_starting_kernel_aklr_fails_stops_with_its_findings(aklr_root: Path, tmp_path: Path):
    run = _materialize(
        aklr_root,
        tmp_path,
        kernel='"""Wrong."""\n\n\ndef run(*, a, b, trans_b, bias, out_dtype, out):\n    pass\n',
    )
    with pytest.raises(workspace.StartingKernelError, match="numeric_mismatch"):
        workspace.check_starting_kernel(run)


def test_aklr_without_a_verdict_is_not_read_as_a_failing_kernel(aklr_root: Path, tmp_path: Path):
    run = _materialize(aklr_root, tmp_path)
    (aklr_root / "aklr" / "__main__.py").write_text("raise SystemExit(3)\n", encoding="utf-8")
    with pytest.raises(workspace.StartingKernelError, match="no verdict"):
        workspace.check_starting_kernel(run)


def test_the_schema_found_by_name_is_the_kernel_less_one(aklr_root: Path):
    kernel = [{"path": "kernel.py", "content": "def run():\n    pass\n"}]
    write_schema(aklr_root, schema_payload(sources=kernel), uuid="fedcba9876543210")
    assert not load(find(aklr_root, SCHEMA_NAME)).path.name.startswith("fedcba")


def test_a_missing_schema_names_where_it_looked(aklr_root: Path):
    with pytest.raises(SchemaError, match="no kernel-less schema 'absent'"):
        find(aklr_root, "absent")


def test_two_kernel_less_schemas_of_one_name_are_refused(aklr_root: Path):
    write_schema(aklr_root, schema_payload(), uuid="fedcba9876543210")
    with pytest.raises(SchemaError, match="expected one"):
        find(aklr_root, SCHEMA_NAME)


def test_a_starting_kernels_directory_gives_each_module_by_name(tmp_path: Path):
    (tmp_path / "kernel.py").write_text("from .gemm import gemm\n", encoding="utf-8")
    (tmp_path / "gemm.py").write_text("def gemm(): pass\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("not a module\n", encoding="utf-8")
    assert sorted(workspace.read_starting_kernel(tmp_path)) == ["gemm.py", "kernel.py"]
    assert list(workspace.read_starting_kernel(tmp_path / "gemm.py")) == ["kernel.py"]


@pytest.mark.parametrize("files", [["gemm.py"], ["kernel.py", "driver.py"]])
def test_a_starting_kernels_directory_needs_kernel_py_and_no_driver(tmp_path: Path, files):
    for name in files:
        (tmp_path / name).write_text("\n", encoding="utf-8")
    with pytest.raises(workspace.StartingKernelError, match="kernel.py"):
        workspace.read_starting_kernel(tmp_path)


def test_kernelforge_is_given_every_file_of_a_kernel_of_several(aklr_root: Path, tmp_path: Path):
    """--source-files names the modules beside --kernel; a resume refuses it again, like --kernel."""
    run = workspace.materialize(
        load(find(aklr_root, SCHEMA_NAME)),
        tmp_path / "run",
        aklr_root=aklr_root,
        language="flydsl",
        starting_kernel={"kernel.py": KERNEL, "gemm.py": "\n"},
        anchor="baseline",
    )
    start, resume = workspace.forge_loop_commands(
        run, aklr_root=aklr_root, language="flydsl", gpu_target="gfx950", anchored=True
    )
    assert start[start.index("--source-files") + 1] == "gemm.py,kernel.py"
    assert "--source-files" not in resume
    single = _materialize(aklr_root, tmp_path / "single")
    start, _ = workspace.forge_loop_commands(
        single,
        aklr_root=aklr_root,
        language="flydsl",
        gpu_target="gfx950",
        anchored=True,
    )
    assert "--source-files" not in start


def test_the_op_folder_comes_from_where_aklr_keeps_the_schema(aklr_root: Path):
    assert load(find(aklr_root, SCHEMA_NAME)).op_dir == "aklr/plugins/aiter/provider/gemm"


@pytest.mark.parametrize(
    "op_path", ["vllm/models/kimi_k3/mla_front", "sglang/layers/attention", "aiter/norm"]
)
def test_a_schema_of_any_plugin_is_found_and_keeps_its_plugin_path(tmp_path: Path, op_path):
    root = install_aklr(tmp_path / "aklr_checkout")
    write_schema(root, schema_payload("plugin_demo"), op_path=op_path)
    assert load(find(root, "plugin_demo")).op_dir == f"aklr/plugins/{op_path}"


def test_a_schema_outside_a_checkout_keeps_its_op_folder(aklr_root: Path, tmp_path: Path):
    copy = tmp_path / "gemm/impls/flydsl" / SCHEMA_NAME / "0123456789abcdef.json"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(find(aklr_root, SCHEMA_NAME), copy)
    assert load(copy).op_dir == "gemm"


@pytest.mark.parametrize("parent", ["copy", "a/b/c/d"])
def test_a_schema_outside_aklr_ops_is_refused(aklr_root: Path, tmp_path: Path, parent):
    """A delivered kernel goes to the schema's op folder, which only AKLR's layout names."""
    copy = tmp_path / parent / "schema.json"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(find(aklr_root, SCHEMA_NAME), copy)
    with pytest.raises(SchemaError, match="not under aklr/plugins/"):
        load(copy)


def _package(root: Path, dotted: str, init: str = "") -> None:
    path = root.joinpath(*dotted.split("."))
    for parent in [path, *path.parents]:
        if parent == root:
            break
        parent.mkdir(parents=True, exist_ok=True)
        (parent / "__init__.py").touch()
    (path / "__init__.py").write_text(init, encoding="utf-8")


@pytest.mark.parametrize(
    ("init", "found"),
    [("", True), ("raise RuntimeError('the plugin does not match this Triton')", False), (None, False)],
)
def test_has_tlx_is_whether_this_interpreter_imports_tlx(tmp_path: Path, monkeypatch, init, found):
    """A TLX build that fails on import counts as no TLX: the task stays plain Triton."""
    _package(tmp_path, "triton.language.extra")
    if init is not None:
        _package(tmp_path, "triton.language.extra.tlx", init)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    assert workspace.has_tlx() is found


@pytest.mark.parametrize("k", [64, 128, 192, 4096])
def test_the_warp_pipelined_seed_refuses_a_k_shorter_than_its_ring(monkeypatch, k: int):
    """The seed's prologue fills its three LDS slots with three K tiles of 64: a shorter K would read past each row."""
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            return lambda *args, **meta: launches.append(meta)

    triton = types.ModuleType("triton")
    triton.cdiv = lambda a, b: -(-a // b)
    triton.jit = lambda *_, **__: lambda fn: Kernel()
    language = types.ModuleType("triton.language")
    language.constexpr = int
    for name, module in [
        ("triton", triton),
        ("triton.language", language),
        ("triton.language.extra", types.ModuleType("triton.language.extra")),
        ("triton.language.extra.tlx", types.ModuleType("triton.language.extra.tlx")),
    ]:
        monkeypatch.setitem(sys.modules, name, module)
    run = runpy.run_path(str(SEED))["run"]
    a, b = types.SimpleNamespace(shape=(16, k)), types.SimpleNamespace(shape=(256, k))
    if k < 192:
        with pytest.raises(
            AssertionError, match=f"K={k}: this kernel needs K a multiple of 64 and at least 192"
        ):
            run(a=a, b=b, trans_b=True, bias=None, out_dtype=None, out=None)
    else:
        run(a=a, b=b, trans_b=True, bias=None, out_dtype=None, out=None)
        assert launches[0]["K"] == k

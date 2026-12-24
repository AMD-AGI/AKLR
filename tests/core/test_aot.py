# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernels compiled ahead: which artifact build loads, what it does without one, and making artifacts."""

import hashlib
import importlib
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from aklr.__main__ import main
from aklr.core.aot import compile as aot
from aklr.core.kernel import Kernel, build
from aklr.core.kernel.build import (
    BUILDERS,
    AsmBuilder,
    Builder,
    FlydslBuilder,
    TritonBuilder,
    _unload,
    artifact_path,
    missing_to_load,
    write_sources,
)
from aklr.core.platform import versions
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain
from tests.fake_op.kernels import (
    another_arch,
    asm_kernel_file,
    call,
    here,
    hip_kernel_file,
    kernel_file,
    results_file,
    workload,
    write,
)
from tests.machine import needs_asm, needs_flydsl, needs_hip, needs_triton

# An entry of an asm kernel that launches nothing, so that it runs on any machine
CPU_ENTRY = "def run(a, b, negate=False, *, launch):\n    return -(a + b) if negate else a + b\n"
# A triton kernel whose entry compiles as precompile does and launches nothing, so that it runs on any
# machine. Each number of rows is a version of its own.
TRITON_SOURCE = """import triton
import triton.language as tl


@triton.jit
def add(a, b, y, n, ROWS: tl.constexpr):
    i = tl.program_id(0) * 64 + tl.arange(0, 64)
    tl.store(y + i, tl.load(a + i, mask=i < n) + tl.load(b + i, mask=i < n), mask=i < n)


def compiles(a, b, negate=False):
    add.warmup(a, b, a, a.numel(), a.shape[0], grid=(1,))


def compiles_too(a, b, negate=False):
    compiles(a, b)


def compiles_nothing(a, b, negate=False):
    pass


def launches(a, b, negate=False):
    add[(1,)](a, b, a, a.numel(), a.shape[0])


def run(a, b, negate=False):
    compiles(a, b)
    return -(a + b) if negate else a + b
"""
# A flydsl kernel as TRITON_SOURCE is one of triton. Each number of rows is a version of its own.
FLYDSL_SOURCE = """import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def add_kernel(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, rows: fx.Constexpr[int]):
    i = fx.block_idx.x * 64 + fx.thread_idx.x
    y[i] = a[i] + b[i] * float(rows)


@flyc.jit
def add(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, rows: fx.Constexpr[int], stream: fx.Stream):
    add_kernel(a, b, y, rows).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def compiles(a, b, negate=False):
    flyc.compile(add, a.view(-1), b.view(-1), a.view(-1), a.shape[0], fx.Stream(None))


def compiles_nothing(a, b, negate=False):
    pass


def launches(a, b, negate=False):
    add(a.view(-1), b.view(-1), a.view(-1), a.shape[0], fx.Stream(None))


def run(a, b, negate=False):
    compiles(a, b)
    return -(a + b) if negate else a + b
"""
# Put at the end of the operator's file: it makes the inputs of a range of rows at its two ends.
RANGE_INITIALIZER = """

class RangeInitializer(Initializer):
    def generate(self, workload, seed):
        rows = workload.axes["m"].to_json()
        sizes = rows["range"] if "range" in rows else [rows["fixed"]]
        return [{"a": torch.ones(m, 8), "b": torch.ones(m, 8), "negate": False} for m in sizes]


Sum.initializer = RangeInitializer
"""
# Put at the end of the operator's file, which the process compiling a kernel imports: there a hip kernel's
# source is Python, run in place of compiling it.
FAKE_BUILDER = """

from aklr.core.kernel.build import BUILDERS, Builder


class FakeBuilder(Builder):
    def load(self, kernel, directory):
        exec(kernel.sources["kernel.hip"], {"directory": directory})


BUILDERS["hip"] = FakeBuilder()
"""
COMPILES = """
(directory / "key" / "src").mkdir(parents=True)
for left in ("key/src/kernel.hip", "key/kernel.o", "key/build.ninja", "key/lock", "key.lock"):
    (directory / left).touch()
for needed in ("key/aklr_hip.so", "key/compiled"):
    (directory / needed).touch()
"""


@pytest.fixture
def aot_dir(monkeypatch, tmp_path_factory):
    """Where artifacts are loaded from: the test's own directory, empty."""
    directory = tmp_path_factory.mktemp("aot")
    # the module by its name: the package's attribute build is the function
    monkeypatch.setattr(importlib.import_module("aklr.core.kernel.build"), "AOT_DIR", directory)
    monkeypatch.setattr("aklr.__main__.AOT_DIR", directory)
    return directory


@pytest.fixture
def log(monkeypatch, caplog):
    monkeypatch.setattr(logging.getLogger("aklr"), "propagate", True)  # to caplog
    caplog.set_level(logging.INFO, logger="aklr")
    return caplog


@pytest.fixture
def loads(monkeypatch):
    """Has build return the directory it loads a triton kernel from."""

    class Directory(Builder):
        def load(self, kernel, directory):
            return directory

    monkeypatch.setitem(BUILDERS, "triton", Directory())


@pytest.fixture
def fake_hip(operator, hip_version):
    """Has the processes that compile the operator's hip kernels use FakeBuilder."""
    with open(inspect.getfile(operator), "a") as file:
        file.write(FAKE_BUILDER)


def put_artifact(aot_dir: Path, kernel: Kernel, **other_versions: str) -> Path:
    """The kernel's sources as an artifact, of the toolchain here but for other_versions."""
    write_sources(kernel.sources, aot_dir / artifact_path(kernel))
    (aot_dir / "manifest.json").write_text(json.dumps({"toolchain": toolchain() | other_versions}))
    return aot_dir / artifact_path(kernel)


def put_asm_artifact(aot_dir: Path, kernel: Kernel) -> Path:
    """An asm kernel's artifact, its code object empty."""
    directory = put_artifact(aot_dir, kernel)
    key = hashlib.sha256(json.dumps([torch.version.hip, kernel.arch]).encode()).hexdigest()[:16]
    (directory / key).mkdir()
    for name, text in {"kernel.co": "", "kernel.json": "{}", "assembled": ""}.items():
        (directory / key / name).write_text(text)
    return directory


def files_in(directory: Path) -> set[str]:
    """All but the bytecode, which Python leaves beside the sources it imports where it can."""
    return {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path.parent.name != "__pycache__"
    }


def put_kernel(operator, kernel_id: str, kernel: dict) -> Path:
    write(operator, kernel_id, kernel, results=None)
    return Path(inspect.getfile(operator)).parent / "impls" / kernel["arch"] / f"{kernel_id}.json"


def hip(source: str = COMPILES, arch: Arch | None = None) -> dict:
    return hip_kernel_file([workload(4)], source) | {"arch": arch or here()}


# ---- loading ----


def test_a_kernel_compiled_ahead_is_loaded_from_its_artifact(operator, aot_dir, kernel_cache, loads, log):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    directory = put_artifact(aot_dir, kernel)
    assert build(kernel) == directory
    assert not any(kernel_cache.iterdir())
    assert "kernel 000000a1 is compiled ahead" in log.text


def test_a_kernel_of_other_code_than_the_artifacts_is_compiled_just_in_time(
    operator, aot_dir, kernel_cache, loads, log
):
    put_artifact(aot_dir, Kernel.from_json("000000a1", operator, kernel_file([workload(4)])))
    changed = Kernel.from_json("000000a1", operator, kernel_file([workload(4)], source="#\n"))
    assert build(changed).parent == kernel_cache
    assert "kernel 000000a1 is compiled just in time" in log.text


def test_a_kernel_is_loaded_from_the_artifact_of_its_arch(operator, aot_dir, loads):
    data = kernel_file([workload(4)])
    kernels = [Kernel.from_json("000000a1", operator, data | {"arch": arch}) for arch in Arch]
    for kernel in kernels:
        put_artifact(aot_dir, kernel)
    assert [build(kernel).relative_to(aot_dir).parts[0] for kernel in kernels] == list(Arch)


def test_artifacts_of_another_toolchain_are_not_used_and_one_warning_names_what_differs(
    operator, aot_dir, kernel_cache, loads, log
):
    for source in ("#\n", "##\n"):
        kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)], source))
        put_artifact(aot_dir, kernel, torch="0.0.1")
        assert build(kernel).parent == kernel_cache
    (warning,) = [record for record in log.records if record.levelname == "WARNING"]
    assert warning.message.endswith(f"are not used: torch is {torch.__version__}, was 0.0.1")


@pytest.mark.parametrize("manifest", [None, "", "[]", '{"toolchain": 1}'])
def test_artifacts_without_a_manifest_that_can_be_read_are_not_used(
    operator, aot_dir, kernel_cache, loads, log, manifest
):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    put_artifact(aot_dir, kernel)
    (aot_dir / "manifest.json").unlink()
    if manifest is not None:
        (aot_dir / "manifest.json").write_text(manifest)
    assert build(kernel).parent == kernel_cache
    assert "manifest.json is missing or cannot be read" in log.text


def test_with_jit_disabled_a_kernel_not_compiled_ahead_raises_though_it_is_in_the_cache(
    operator, aot_dir, loads, monkeypatch
):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    build(kernel)
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    with pytest.raises(RuntimeError, match=r"kernel 000000a1 of .* is not compiled ahead.*aot build"):
        build(kernel)


@pytest.mark.parametrize("disable_jit", ["0", "1"])
@pytest.mark.parametrize("file", [hip_kernel_file, asm_kernel_file])
def test_an_artifact_without_its_compiled_code_raises_and_nothing_is_compiled_into_it(
    operator, aot_dir, monkeypatch, file, disable_jit
):
    data = file([workload(4)])
    data["sources"]["other"] = "code no other test loads: a process loads a hip library of one code once"
    kernel = Kernel.from_json("000000a1", operator, data)
    directory = put_artifact(aot_dir, kernel)
    monkeypatch.setenv("AKLR_DISABLE_JIT", disable_jit)
    with pytest.raises(RuntimeError, match="lacks the compiled code"):
        build(kernel)
    assert files_in(directory) == set(kernel.sources)


def test_an_artifact_is_loaded_where_it_is_read_only(operator, aot_dir, monkeypatch):
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    entry = CPU_ENTRY + "# read only\n"  # code no other test imports
    kernel = Kernel.from_json("000000a1", operator, asm_kernel_file([workload(4)], entry))
    directory = put_asm_artifact(aot_dir, kernel)
    directories = [directory, *(path for path in directory.rglob("*") if path.is_dir())]
    before = files_in(aot_dir)
    a, b = call(4)
    for path in directories:
        path.chmod(0o555)
    try:
        assert torch.equal(build(kernel)(a, b), a + b)
    finally:
        for path in directories:
            path.chmod(0o755)
    assert files_in(aot_dir) == before


def test_a_kernel_compiled_ahead_is_usable_without_the_tools_that_build_it(operator, aot_dir, monkeypatch):
    monkeypatch.setattr(versions, "can_build", lambda language: False)
    kernel = Kernel.from_json("000000a1", operator, asm_kernel_file([workload(4)]))
    (missing,) = missing_to_load(kernel)
    assert "the tools that build asm kernels are not here" in missing
    put_asm_artifact(aot_dir, kernel)
    assert missing_to_load(kernel) == []


# ---- the build log ----


@pytest.fixture
def assembled(operator, monkeypatch):
    """An asm kernel, and an AsmBuilder that needs no assembler."""

    def assemble(self, kernel, directory, file):
        file.parent.mkdir()
        file.write_bytes(b"")
        file.with_suffix(".json").write_text("{}")

    monkeypatch.setattr(AsmBuilder, "_assemble", assemble)
    monkeypatch.setitem(BUILDERS, "asm", AsmBuilder())
    return Kernel.from_json("000000a1", operator, asm_kernel_file([workload(4)], CPU_ENTRY))


def test_the_build_log_has_a_line_per_compiled_kernel_and_none_for_a_hit(assembled, monkeypatch, tmp_path):
    path = tmp_path / "builds.jsonl"
    monkeypatch.setenv("AKLR_BUILD_LOG", str(path))
    build(assembled)
    monkeypatch.setitem(BUILDERS, "asm", AsmBuilder())  # as in another process
    build(assembled)
    (line,) = map(json.loads, path.read_text().splitlines())
    assert line.keys() == {"language", "kernel", "name", "seconds", "pid", "time"}
    assert (line["language"], line["kernel"], line["pid"]) == ("asm", "000000a1", os.getpid())


def test_a_build_log_that_cannot_be_written_is_warned_of_and_the_kernel_is_built(
    assembled, monkeypatch, tmp_path, log
):
    monkeypatch.setenv("AKLR_BUILD_LOG", str(tmp_path))  # a directory
    a, b = call(4)
    assert torch.equal(build(assembled)(a, b), a + b)
    assert "AKLR_BUILD_LOG: compiled kernels are not logged" in log.text


# ---- making artifacts ----


def test_kernel_files_of_one_code_are_compiled_once_and_only_what_loading_needs_is_kept(
    operator, aot_dir, fake_hip
):
    one = put_kernel(operator, "000000b1", hip())
    same = put_kernel(operator, "000000b2", hip() | {"workloads": [workload(5)]})
    report = aot.build_artifacts([one, same], here(), aot_dir)
    assert report.compiled == [f"{one}, {same}"] and not report.failed and not report.left_out
    (directory,) = (aot_dir / here() / operator.name).iterdir()
    assert files_in(directory) == {"kernel.hip", "key/aklr_hip.so", "key/compiled"}
    assert {path.name for path in aot_dir.iterdir()} == {here(), "manifest.json"}


def test_a_code_that_fails_in_any_way_is_told_with_its_reason_and_the_others_are_compiled(
    operator, aot_dir, fake_hip, monkeypatch, tmp_path
):
    child = tmp_path / "child"  # the id of a process that the one compiling starts, as it does a compiler
    sources = {
        "000000b1": COMPILES,
        "000000b2": "raise RuntimeError('invalid instruction')",
        "000000b3": "import os; os.abort()",
        "000000b4": "",  # writes no artifact
        "000000b5": "import subprocess, time\n"
        f"open({str(child)!r}, 'w').write(str(subprocess.Popen(['sleep', '600']).pid))\ntime.sleep(600)",
    }
    files = {name: put_kernel(operator, name, hip(source)) for name, source in sources.items()}
    monkeypatch.setattr(aot, "TIMEOUT_S", 20)  # enough for a process to import torch
    report = aot.build_artifacts(list(files.values()), here(), aot_dir, workers=5)
    assert report.compiled == [str(files["000000b1"])]
    reasons = {name: report.failed[str(files[name])] for name in list(sources)[1:]}
    assert "RuntimeError: invalid instruction" in reasons["000000b2"]
    assert "exit code -6" in reasons["000000b3"]
    assert "it wrote no artifact" in reasons["000000b4"]
    assert reasons["000000b5"] == "not done in 20 s"
    status = Path("/proc", child.read_text(), "stat")
    assert not status.exists() or status.read_text().rsplit(")", 1)[1].split()[0] == "Z"  # killed too


def test_a_failed_build_leaves_the_artifacts_as_they_were(operator, aot_dir, fake_hip):
    aot.build_artifacts([put_kernel(operator, "000000b1", hip())], here(), aot_dir)
    before = files_in(aot_dir)
    good = put_kernel(operator, "000000b2", hip(COMPILES + "#\n"))
    bad = put_kernel(operator, "000000b3", hip("raise ValueError"))
    report = aot.build_artifacts([good, bad], here(), aot_dir)
    assert (report.compiled, list(report.failed)) == ([str(good)], [str(bad)])
    assert files_in(aot_dir) == before


def test_a_build_replaces_its_archs_artifacts_and_leaves_the_other_archs(operator, aot_dir, fake_hip):
    old = put_kernel(operator, "000000b1", hip())
    new = put_kernel(operator, "000000b2", hip(COMPILES + "#\n"))
    other = put_kernel(operator, "000000b3", hip(arch=another_arch()))
    aot.build_artifacts([other], another_arch(), aot_dir)
    others = files_in(aot_dir / another_arch())
    aot.build_artifacts([old], here(), aot_dir)
    (replaced,) = (aot_dir / here() / operator.name).iterdir()
    aot.build_artifacts([new], here(), aot_dir)
    (left,) = (aot_dir / here() / operator.name).iterdir()
    assert left != replaced
    assert files_in(aot_dir / another_arch()) == others


def test_a_build_beside_another_archs_artifacts_of_another_toolchain_raises(operator, aot_dir, fake_hip):
    other = Kernel.from_json("000000b1", operator, hip(arch=another_arch()))
    put_artifact(aot_dir, other, torch="0.0.1")
    before = files_in(aot_dir)
    with pytest.raises(ValueError, match=r"of another toolchain: .*was 0\.0\.1"):
        aot.build_artifacts([put_kernel(operator, "000000b2", hip())], here(), aot_dir)
    assert files_in(aot_dir) == before


def test_a_kernel_not_compiled_ahead_is_told_with_the_reason(operator, aot_dir, fake_hip):
    kernels = {
        "000000b1": (kernel_file([workload(4)]), "it has no precompile"),
        "000000b4": (
            kernel_file([workload(4)]) | {"language": "flydsl", "requires": {"flydsl": ">=0"}},
            "it has no precompile",
        ),
        "000000b2": (hip() | {"requires": {"hip": ">=99"}}, "is not >=99"),
        "000000b3": (hip(arch=another_arch()), f"it is for {another_arch()}"),
    }
    files = {name: put_kernel(operator, name, kernel) for name, (kernel, _) in kernels.items()}
    report = aot.build_artifacts(list(files.values()), here(), aot_dir)
    assert not report.compiled and not report.failed
    for name, (_, reason) in kernels.items():
        assert reason in report.left_out[str(files[name])]
        assert str(files[name]) in report.text()


def test_qualified_leaves_out_kernels_that_no_results_of_their_code_qualify(operator, aot_dir, fake_hip):
    files = {}
    for kernel_id, of_other_code, speedup in [
        ("000000b1", False, 2.0),
        ("000000b2", False, 1.0),  # too slow
        ("000000b3", True, 2.0),
    ]:
        kernel = hip(COMPILES + f"# {kernel_id}\n")
        results = results_file(operator, kernel_id, hip() if of_other_code else kernel, [speedup])
        write(operator, kernel_id, kernel, results)
        files[kernel_id] = Path(inspect.getfile(operator)).parent / "impls" / here() / f"{kernel_id}.json"
    files["000000b4"] = put_kernel(operator, "000000b4", hip(COMPILES + "# no results\n"))
    report = aot.build_artifacts(list(files.values()), here(), aot_dir, qualified=True)
    assert report.compiled == [str(files["000000b1"])]
    assert list(report.left_out) == [str(files[name]) for name in ("000000b2", "000000b3", "000000b4")]


def test_a_code_object_for_another_arch_is_no_artifact(operator, tmp_path):
    kernel = Kernel.from_json("000000b1", operator, asm_kernel_file([workload(4)]))
    (tmp_path / "key").mkdir()
    for name in ("kernel.json", "assembled"):
        (tmp_path / "key" / name).touch()
    (tmp_path / "key" / "kernel.co").write_bytes(bytes(48) + bytes([aot._ELF_MACHINE[another_arch()]]))
    assert f"its code object is not for {here()}" in aot._strip(kernel, tmp_path)


def test_the_commands_tell_what_was_built_and_fail_where_a_kernel_did(
    operator, aot_dir, fake_hip, monkeypatch, capsys
):
    def run(*arguments: str) -> tuple[int, str]:
        monkeypatch.setattr(sys, "argv", ["aklr", "aot", *arguments])
        return main(), capsys.readouterr().out

    file = put_kernel(operator, "000000b1", hip())
    code, printed = run("build", "--arch", here(), "--kernels", str(file))
    assert code == 0 and f"compiled  {file}" in printed
    code, printed = run("show")
    assert code == 0 and f"{here()}: 1 compiled ahead" in printed and "it is the toolchain here" in printed
    file = put_kernel(operator, "000000b1", hip("raise ValueError"))
    code, printed = run("build", "--arch", here(), "--kernels", str(file))
    assert code == 1 and f"FAILED  {file}" in printed


@pytest.mark.parametrize("arch", list(Arch))
@pytest.mark.parametrize(
    "file",
    [pytest.param(hip_kernel_file, marks=needs_hip), pytest.param(asm_kernel_file, marks=needs_asm)],
)
def test_a_real_kernel_compiled_ahead_is_loaded_with_jit_disabled(operator, aot_dir, monkeypatch, file, arch):
    data = file([workload(4)]) | {"arch": arch}
    # code of this test and arch alone: a process loads a hip library of one code once
    data["sources"] = {
        name: source.replace(here(), arch) + ("" if name.endswith(".py") else f"\n// ahead for {arch}\n")
        for name, source in data["sources"].items()
    }
    path = put_kernel(operator, "000000b1", data)
    report = aot.build_artifacts([path], arch, aot_dir)
    assert report.compiled == [str(path)], report.text()
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    before = files_in(aot_dir)
    run = build(Kernel.from_json("000000b1", operator, data))
    assert str(inspect.signature(run)) == "(a, b, negate=False)"
    assert files_in(aot_dir) == before
    if torch.cuda.is_available() and arch == here():
        a, b = call(4)
        assert torch.equal(run(a, b), a + b)


# ---- triton ----


@pytest.fixture
def no_kernels_loaded():
    """No kernel's modules, as in a process of its own."""

    def forget_kernels():
        for package in {name.partition(".")[0] for name in sys.modules if name.startswith("_aklr_")}:
            _unload(package)

    forget_kernels()
    yield
    forget_kernels()


@pytest.fixture
def triton_cache(monkeypatch, tmp_path_factory, no_kernels_loaded):
    """Triton as in a process of its own, for no GPU: its cache, empty, which this gives, and no listener."""
    pytest.importorskip("triton")
    from triton import knobs
    from triton.runtime.driver import driver

    directory = tmp_path_factory.mktemp("triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(directory))
    monkeypatch.setattr(knobs.compilation, "listener", None)
    monkeypatch.setattr(driver, "_active", None)
    monkeypatch.setitem(BUILDERS, "triton", TritonBuilder())
    return directory


def triton_file(rows: list, precompile: str = "compiles", arch: Arch | None = None) -> dict:
    """A kernel file's JSON of TRITON_SOURCE, with a workload per number of rows."""
    return kernel_file([workload(m) for m in rows], TRITON_SOURCE) | {
        "arch": arch or here(),
        "precompile": f"kernel.py::{precompile}",
    }


def compiled_ahead(operator, out: Path, rows: list, arch: Arch | None = None) -> Kernel:
    """The kernel of triton_file, its artifact in out, and Triton compiling for its arch in this process."""
    data = triton_file(rows, arch=arch)
    report = aot.build_artifacts([put_kernel(operator, "000000b1", data)], Arch(data["arch"]), out)
    assert not report.failed and report.compiled, report.text()
    aot._have_triton_compile_for(data["arch"])
    return Kernel.from_json("000000b1", operator, data)


def listen(monkeypatch) -> list[bool]:
    """Whether each function Triton is asked for from now on was in its cache."""
    from triton import knobs

    hits = []
    monkeypatch.setattr(knobs.compilation, "listener", lambda **kwargs: hits.append(kwargs["cache_hit"]))
    return hits


def cpu_call(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ones(rows, 8), torch.ones(rows, 8)


@needs_triton
@pytest.mark.parametrize("arch", list(Arch))
def test_a_triton_kernel_compiled_ahead_and_moved_is_found_in_an_empty_cache(
    operator, aot_dir, triton_cache, monkeypatch, tmp_path, arch
):
    kernel = compiled_ahead(operator, tmp_path / "built", [4, 8], arch)
    aot_dir.rmdir()
    shutil.move(tmp_path / "built", aot_dir)
    hits = listen(monkeypatch)
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    run = build(kernel)
    for rows in (4, 8):
        a, b = cpu_call(rows)
        assert torch.equal(run(a, b), a + b)
    assert hits == [True, True]
    assert str(inspect.signature(run)) == "(a, b, negate=False)"


@needs_triton
def test_a_triton_artifact_holds_the_sources_and_what_triton_loads(operator, aot_dir, triton_cache):
    kernel = compiled_ahead(operator, aot_dir, [4])
    artifact = aot_dir / artifact_path(kernel)
    (key,) = (artifact / "cache").iterdir()
    of_function = {"__grp__add.json", "add.hsaco", "add.json"}
    found = {str(path.relative_to(artifact)) for path in artifact.rglob("*") if path.is_file()}
    assert found == {"kernel.py", *(f"cache/{key.name}/{name}" for name in of_function)}


@needs_triton
def test_a_kernel_compiled_in_two_directories_has_the_same_keys(operator, triton_cache, tmp_path):
    keys = []
    for name in ("one", "two"):
        kernel = compiled_ahead(operator, tmp_path / name, [4, 8])
        keys.append({key.name for key in (tmp_path / name / artifact_path(kernel) / "cache").iterdir()})
    assert keys[0] == keys[1] and len(keys[0]) == 2


@needs_triton
def test_the_workloads_of_all_files_of_one_code_are_compiled(operator, aot_dir, triton_cache):
    files = [
        put_kernel(operator, kernel_id, triton_file([m]))
        for kernel_id, m in {"000000b1": 4, "000000b2": 8}.items()
    ]
    report = aot.build_artifacts(files, here(), aot_dir)
    assert report.compiled == [", ".join(map(str, files))], report.text()
    assert len(list((aot_dir / here()).glob("*/*/cache/*"))) == 2


@pytest.mark.parametrize("other", ["kernel.py::compiles_too", None])
def test_files_of_one_code_with_different_precompiles_fail_and_are_named(operator, aot_dir, other):
    one = put_kernel(operator, "000000b1", triton_file([4]))
    data = triton_file([8])
    del data["precompile"]
    two = put_kernel(operator, "000000b2", data | ({"precompile": other} if other else {}))
    report = aot.build_artifacts([one, two], here(), aot_dir)
    ((names, reason),) = report.failed.items()
    assert names == f"{one}, {two}"
    assert f"{one}: kernel.py::compiles" in reason and f"{two}: {other}" in reason
    assert not any(aot_dir.iterdir())


@needs_triton
@pytest.mark.parametrize(
    ("precompile", "said"),
    [
        ("compiles_nothing", "it wrote no artifact"),
        ("launches", "add is launched while compiling ahead, where there is no GPU"),
    ],
)
def test_a_precompile_that_compiles_nothing_or_launches_fails(operator, aot_dir, precompile, said):
    file = put_kernel(operator, "000000b1", triton_file([4], precompile))
    report = aot.build_artifacts([file], here(), aot_dir)
    assert said in report.failed[str(file)]


@needs_triton
def test_the_report_names_the_compiled_kernels_with_a_workload_of_a_range(operator, aot_dir, triton_cache):
    with open(inspect.getfile(operator), "a") as file:
        file.write(RANGE_INITIALIZER)
    fixed = put_kernel(operator, "000000b1", triton_file([4]))
    ranged = put_kernel(operator, "000000b2", triton_file([(1, 16)]))
    report = aot.build_artifacts([fixed, ranged], here(), aot_dir)
    assert report.compiled == [f"{fixed}, {ranged}"], report.text()
    assert report.not_fixed == [str(ranged)]
    assert f"compiled as far as its precompile does  {ranged}" in report.text()


@needs_triton
def test_with_jit_disabled_a_version_not_compiled_ahead_raises_and_names_the_function(
    operator, aot_dir, triton_cache, monkeypatch
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    run = build(kernel)
    run(*cpu_call(4))
    with pytest.raises(
        RuntimeError, match=r"kernel 000000b1 of .*a version of add that is not compiled ahead"
    ):
        run(*cpu_call(8))


@needs_triton
@pytest.mark.parametrize("disable_jit", ["0", "1"])
def test_the_build_log_has_a_line_per_version_a_triton_kernel_compiles_and_none_for_a_hit(
    operator, aot_dir, triton_cache, monkeypatch, tmp_path, disable_jit
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    log_file = tmp_path / "builds.jsonl"
    monkeypatch.setenv("AKLR_BUILD_LOG", str(log_file))
    monkeypatch.setenv("AKLR_DISABLE_JIT", disable_jit)
    hits = listen(monkeypatch)
    run = build(kernel)
    run(*cpu_call(4))
    assert not log_file.exists()
    if disable_jit == "1":
        with pytest.raises(RuntimeError, match="forbids compiling it now"):
            run(*cpu_call(8))
    else:
        run(*cpu_call(8))
        run(*cpu_call(8))
    (line,) = map(json.loads, log_file.read_text().splitlines())
    assert (line["language"], line["kernel"], line["name"]) == ("triton", "000000b1", "add")
    assert 0 < line["seconds"] < 600
    assert hits == [True, False]  # the listener set before is still called


@needs_triton
def test_what_the_engine_has_triton_compile_is_neither_logged_nor_refused(
    operator, aot_dir, triton_cache, monkeypatch, tmp_path
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    monkeypatch.setenv("AKLR_BUILD_LOG", str(tmp_path / "builds.jsonl"))
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    hits = listen(monkeypatch)
    run = build(kernel)
    run.__wrapped__(*cpu_call(8))  # outside a call of the kernel, as the engine's own are
    assert hits == [False]
    assert not (tmp_path / "builds.jsonl").exists()


@needs_triton
def test_with_neither_variable_set_a_triton_kernels_own_function_is_returned(operator, triton_cache):
    from triton import knobs

    run = build(Kernel.from_json("000000b1", operator, triton_file([4])))
    assert run is sys.modules[run.__module__].run
    assert knobs.compilation.listener is None


@needs_triton
def test_an_artifact_wins_over_what_the_cache_holds_by_the_same_name(operator, aot_dir, triton_cache):
    kernel = compiled_ahead(operator, aot_dir, [4])
    (group,) = (aot_dir / artifact_path(kernel) / "cache").glob("*/__grp__*")
    linked = triton_cache / group.parent.name / group.name
    linked.parent.mkdir()
    linked.write_text("half of a gro")
    build(kernel)
    paths = json.loads(linked.read_text())["child_paths"].values()
    assert {Path(path).parent for path in paths} == {group.parent}
    written = linked.stat().st_mtime_ns
    build(kernel)
    assert linked.stat().st_mtime_ns == written  # the same: left as it is


@needs_triton
def test_processes_linking_at_once_leave_every_group_whole(triton_cache, tmp_path):
    for i in range(50):
        (tmp_path / f"KEY{i}").mkdir()
        (tmp_path / f"KEY{i}" / "__grp__add.json").write_text('{"child_paths": {"add.hsaco": "add.hsaco"}}')
    link = (
        "import sys; from pathlib import Path; from aklr.core.kernel.build import TritonBuilder;"
        " TritonBuilder()._link(Path(sys.argv[1]))"
    )
    processes = [subprocess.Popen([sys.executable, "-c", link, str(tmp_path)]) for _ in range(4)]
    assert [process.wait() for process in processes] == [0] * 4
    assert files_in(triton_cache) == {f"KEY{i}/__grp__add.json" for i in range(50)}
    for i in range(50):
        group = json.loads((triton_cache / f"KEY{i}" / "__grp__add.json").read_text())
        assert group == {"child_paths": {"add.hsaco": str(tmp_path / f"KEY{i}" / "add.hsaco")}}


@needs_triton
def test_a_triton_cache_that_cannot_be_written_is_warned_of_and_the_kernel_is_loaded(
    operator, aot_dir, triton_cache, monkeypatch, log, tmp_path
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    (tmp_path / "file").touch()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "file" / "cache"))
    assert callable(build(kernel))
    assert "kernel 000000b1 is compiled ahead, but cannot be put into the cache of triton" in log.text


def test_a_triton_code_object_for_another_arch_is_no_artifact(operator, tmp_path):
    kernel = Kernel.from_json("000000b1", operator, triton_file([4]))
    key = tmp_path / "cache" / "KEY"
    key.mkdir(parents=True)
    for name in ("__grp__add.json", "add.json"):
        (key / name).touch()
    (key / "add.hsaco").write_bytes(bytes(48) + bytes([aot._ELF_MACHINE[another_arch()]]))
    assert f"its code object is not for {here()}" in aot._strip(kernel, tmp_path)


# ---- flydsl ----


@pytest.fixture
def flydsl_cache(monkeypatch, tmp_path_factory, no_kernels_loaded):
    """FlyDSL as in a process of its own that compiles for the arch here without a GPU: its cache, empty,
    which this gives, and its compiler unwatched.
    """
    pytest.importorskip("flydsl")
    from flydsl.compiler.jit_function import MlirCompiler, _flydsl_key_cached

    _flydsl_key_cached.cache_clear()  # part of the keys: in some versions of the arch it was first asked for
    directory = tmp_path_factory.mktemp("flydsl")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(directory))
    monkeypatch.setenv("FLYDSL_GPU_ARCH", here())
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.delenv("ARCH", raising=False)
    monkeypatch.setattr(MlirCompiler, "compile", MlirCompiler.compile)  # put back after the test
    monkeypatch.setitem(BUILDERS, "flydsl", FlydslBuilder())
    return directory


@pytest.fixture
def flydsl_compiles(flydsl_cache, monkeypatch):
    """The names of the functions FlyDSL compiles in this process, as it begins each."""
    from flydsl.compiler.jit_function import MlirCompiler

    names = []
    compile_now = MlirCompiler.compile

    def compile_noted(*args, func_name, **kwargs):
        names.append(func_name)
        return compile_now(*args, func_name=func_name, **kwargs)

    monkeypatch.setattr(MlirCompiler, "compile", compile_noted)
    return names


def flydsl_file(rows: list, precompile: str = "compiles", arch: Arch | None = None) -> dict:
    """A kernel file's JSON of FLYDSL_SOURCE, with a workload per number of rows."""
    return kernel_file([workload(m) for m in rows], FLYDSL_SOURCE) | {
        "arch": arch or here(),
        "language": "flydsl",
        "requires": {"flydsl": ">=0.3.2"},
        "precompile": f"kernel.py::{precompile}",
    }


def flydsl_ahead(operator, out: Path, rows: list, arch: Arch | None = None) -> Kernel:
    """The kernel of flydsl_file, its artifact in out."""
    data = flydsl_file(rows, arch=arch)
    report = aot.build_artifacts([put_kernel(operator, "000000b1", data)], Arch(data["arch"]), out)
    assert not report.failed and report.compiled, report.text()
    return Kernel.from_json("000000b1", operator, data)


def versions_in(cache: Path) -> set[str]:
    """What FlyDSL compiled into cache, as <function>/<key>.pkl."""
    return {str(path.relative_to(cache)) for path in cache.glob("*/*.pkl")}


@needs_flydsl
@pytest.mark.parametrize("arch", list(Arch))
def test_a_flydsl_kernel_compiled_ahead_and_moved_is_found_in_an_empty_cache(
    operator, aot_dir, flydsl_cache, flydsl_compiles, monkeypatch, tmp_path, arch
):
    kernel = flydsl_ahead(operator, tmp_path / "built", [4, 8], arch)
    aot_dir.rmdir()
    shutil.move(tmp_path / "built", aot_dir)
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    run = build(kernel)
    for rows in (4, 8):
        a, b = cpu_call(rows)
        assert torch.equal(run(a, b), a + b)
    assert not flydsl_compiles
    assert versions_in(flydsl_cache) == versions_in(aot_dir / artifact_path(kernel) / "cache")
    assert str(inspect.signature(run)) == "(a, b, negate=False)"


@needs_flydsl
def test_a_flydsl_artifact_holds_the_sources_and_a_file_per_version(operator, aot_dir):
    kernel = flydsl_ahead(operator, aot_dir, [4, 8])
    artifact = aot_dir / artifact_path(kernel)
    compiled = {f"cache/{version}" for version in versions_in(artifact / "cache")}
    assert len(compiled) == 2
    assert {str(path.relative_to(artifact)) for path in artifact.rglob("*") if path.is_file()} == {
        "kernel.py",
        *compiled,
    }


@needs_flydsl
def test_a_flydsl_kernel_is_compiled_for_its_arch_whatever_the_environment_names(
    operator, aot_dir, monkeypatch
):
    for name in ("ARCH", "FLYDSL_GPU_ARCH", "HSA_OVERRIDE_GFX_VERSION"):
        monkeypatch.setenv(name, another_arch())
    flydsl_ahead(operator, aot_dir, [4])  # which fails where the artifact is for another arch


@needs_flydsl
def test_a_flydsl_kernel_compiled_in_two_directories_has_the_same_keys(operator, tmp_path):
    keys = []
    for name in ("one", "two"):
        kernel = flydsl_ahead(operator, tmp_path / name, [4, 8])
        keys.append(versions_in(tmp_path / name / artifact_path(kernel) / "cache"))
    assert keys[0] == keys[1] and len(keys[0]) == 2


@needs_flydsl
def test_a_flydsl_precompile_that_compiles_nothing_fails(operator, aot_dir):
    file = put_kernel(operator, "000000b1", flydsl_file([4], "compiles_nothing"))
    report = aot.build_artifacts([file], here(), aot_dir)
    assert "it wrote no artifact" in report.failed[str(file)]


@needs_flydsl
def test_a_flydsl_precompile_that_asks_for_a_launch_only_compiles(operator, aot_dir):
    file = put_kernel(operator, "000000b1", flydsl_file([4], "launches"))
    report = aot.build_artifacts([file], here(), aot_dir)
    assert report.compiled == [str(file)], report.text()


@needs_flydsl
def test_a_flydsl_version_for_another_arch_is_no_artifact(operator, aot_dir):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    reason = aot._strip(replace(kernel, arch=another_arch()), aot_dir / artifact_path(kernel))
    assert f"its code object is not for {another_arch()}" in reason and here() in reason


@needs_flydsl
def test_with_jit_disabled_a_flydsl_version_not_compiled_ahead_raises_before_it_is_compiled(
    operator, aot_dir, flydsl_cache, flydsl_compiles, monkeypatch
):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    run = build(kernel)
    run(*cpu_call(4))
    for _ in range(2):  # nothing is left that a second call would find
        with pytest.raises(
            RuntimeError, match=r"kernel 000000b1 of .*a version of add that is not compiled ahead"
        ):
            run(*cpu_call(8))
    assert not flydsl_compiles


@needs_flydsl
def test_the_build_log_has_a_line_per_version_a_flydsl_kernel_compiles_and_none_for_a_hit(
    operator, aot_dir, flydsl_cache, flydsl_compiles, monkeypatch, tmp_path
):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    log_file = tmp_path / "builds.jsonl"
    monkeypatch.setenv("AKLR_BUILD_LOG", str(log_file))
    build(kernel)
    run = build(kernel)  # watched once, however many kernels are loaded
    run(*cpu_call(4))
    assert not log_file.exists()
    run(*cpu_call(8))
    run(*cpu_call(8))
    (line,) = map(json.loads, log_file.read_text().splitlines())
    assert (line["language"], line["kernel"], line["name"]) == ("flydsl", "000000b1", "add")
    assert 0 < line["seconds"] < 600
    assert flydsl_compiles == ["add"]


@needs_flydsl
def test_what_the_engine_has_flydsl_compile_is_neither_logged_nor_refused(
    operator, aot_dir, flydsl_cache, flydsl_compiles, monkeypatch, tmp_path
):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    monkeypatch.setenv("AKLR_BUILD_LOG", str(tmp_path / "builds.jsonl"))
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    run = build(kernel)
    run.__wrapped__(*cpu_call(8))  # outside a call of the kernel, as the engine's own are
    assert flydsl_compiles == ["add"]
    assert not (tmp_path / "builds.jsonl").exists()


@needs_flydsl
def test_with_neither_variable_set_nothing_of_flydsl_is_patched(operator, flydsl_cache):
    from flydsl.compiler.jit_function import MlirCompiler

    before = vars(MlirCompiler)["compile"]
    run = build(Kernel.from_json("000000b1", operator, flydsl_file([4])))
    assert run is sys.modules[run.__module__].run
    assert vars(MlirCompiler)["compile"] is before


@needs_flydsl
def test_a_flydsl_artifact_wins_over_what_the_cache_holds_by_the_same_name(operator, aot_dir, flydsl_cache):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    cache = aot_dir / artifact_path(kernel) / "cache"
    (version,) = versions_in(cache)
    linked = flydsl_cache / version
    linked.parent.mkdir()
    linked.write_text("half of a ver")
    build(kernel)
    assert linked.is_symlink() and linked.resolve() == (cache / version).resolve()
    made = linked.lstat().st_ino
    build(kernel)
    assert linked.lstat().st_ino == made  # the same: left as it is


@needs_flydsl
def test_processes_linking_flydsl_versions_at_once_leave_every_link_whole(flydsl_cache, tmp_path):
    names = {f"add/KEY{i}.pkl" for i in range(50)}
    (tmp_path / "add").mkdir()
    for name in names:
        (tmp_path / name).write_text(name)
    link = (
        "import sys; from pathlib import Path; from aklr.core.kernel.build import FlydslBuilder;"
        " FlydslBuilder()._link(Path(sys.argv[1]))"
    )
    processes = [subprocess.Popen([sys.executable, "-c", link, str(tmp_path)]) for _ in range(4)]
    assert [process.wait() for process in processes] == [0] * 4
    assert files_in(flydsl_cache) == names
    assert all((flydsl_cache / name).readlink() == tmp_path / name for name in names)


@needs_flydsl
def test_a_flydsl_cache_that_cannot_be_written_is_warned_of_and_the_kernel_is_loaded(
    operator, aot_dir, flydsl_cache, monkeypatch, log, tmp_path
):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    (tmp_path / "file").touch()
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "file" / "cache"))
    assert callable(build(kernel))
    assert "kernel 000000b1 is compiled ahead, but cannot be put into the cache of flydsl" in log.text

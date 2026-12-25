# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernels compiled ahead: which artifact build loads, what it does without one, and making artifacts."""

import importlib
import inspect
import json
import logging
import pickle
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures.process import BrokenProcessPool
from fnmatch import fnmatch
from pathlib import Path

import pytest
import torch

from aklr.__main__ import main
from aklr.core.kernel import Kernel, aot, build
from aklr.core.kernel.build import (
    BUILDERS,
    Builder,
    HipBuilder,
    _unload,
    artifact_path,
    write_sources,
)
from aklr.core.platform import versions
from aklr.core.platform.device import Arch
from aklr.core.platform.versions import toolchain
from aklr.evaluation.runner import read_kernel
from tests.fake_op.kernels import (
    another_arch,
    asm_kernel_file,
    call,
    here,
    hip_kernel_file,
    kernel_file,
    workload,
    write,
)
from tests.machine import needs_asm, needs_flydsl, needs_hip, needs_triton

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
# Put at the end of the operator's file, which the process compiling a kernel imports: there a hip kernel's
# source is Python, run in place of compiling it.
FAKE_BUILDER = """

from aklr.core.kernel.build import BUILDERS, Builder


class FakeBuilder(Builder):
    def compile(self, kernel, directory):
        exec(kernel.sources["kernel.hip"], {"directory": directory})

    def load(self, kernel, directory):
        pass


BUILDERS["hip"] = FakeBuilder()
"""
COMPILES = """
(directory / "key").mkdir(exist_ok=True)
(directory / "key" / "aklr_hip.so").touch()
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
def compiles(monkeypatch):
    """Has build return the directory it loads a triton kernel from. Gives those it has one compiled in."""
    directories = []

    class Directory(Builder):
        def compile(self, kernel, directory):
            directories.append(directory)

        def load(self, kernel, directory):
            return directory

    monkeypatch.setitem(BUILDERS, "triton", Directory())
    return directories


@pytest.fixture
def fake_hip(operator, monkeypatch):
    """Has the processes that compile the operator's hip kernels use FakeBuilder, on any machine."""
    with open(inspect.getfile(operator), "a") as file:
        file.write(FAKE_BUILDER)
    monkeypatch.setattr(torch.version, "hip", "7.15.26333-abc")
    monkeypatch.setattr(versions, "_can_build", lambda language: True)
    versions.version.cache_clear()
    yield
    versions.version.cache_clear()  # what the tests after ask is read anew


def put_artifact(aot_dir: Path, kernel: Kernel, **other_versions: str) -> Path:
    """The kernel's sources as an artifact, of the toolchain here but for other_versions."""
    write_sources(kernel.sources, aot_dir / artifact_path(kernel))
    manifest = toolchain() | other_versions
    (aot_dir / kernel.arch / "manifest.json").write_text(json.dumps(manifest))
    return aot_dir / artifact_path(kernel)


def files_in(directory: Path) -> set[str]:
    """All but the bytecode, which Python leaves beside the sources it imports where it can."""
    return {
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and path.parent.name != "__pycache__"
    }


def leave_what_a_wheel_has(aot_dir: Path) -> None:
    """Removes the files that pyproject.toml keeps out of a wheel, matched as setuptools does."""
    data = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())
    patterns = data["tool"]["setuptools"]["exclude-package-data"]["aklr"]
    for path in [path for path in aot_dir.rglob("*") if path.is_file()]:
        if any(fnmatch(f"data/aot/{path.relative_to(aot_dir)}", pattern) for pattern in patterns):
            path.unlink()


def put_kernel(operator, kernel_id: str, kernel: dict) -> Path:
    write(operator, kernel_id, kernel, results=None)
    return Path(inspect.getfile(operator)).parent / "impls" / kernel["arch"] / f"{kernel_id}.json"


def build_ahead(files: list[Path], arch: Arch, out: Path, **options: int) -> int:
    return aot.build_artifacts([read_kernel(file) for file in files], arch, out, **options)


def hip(source: str = COMPILES, arch: Arch | None = None) -> dict:
    return hip_kernel_file([workload(4)], source) | {"arch": arch or here()}


# ---- loading ----


def test_a_kernel_compiled_ahead_is_loaded_from_its_artifact(operator, aot_dir, kernel_cache, compiles, log):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    directory = put_artifact(aot_dir, kernel)
    assert build(kernel) == directory
    assert not compiles and not any(kernel_cache.iterdir())
    assert "kernel 000000a1 is compiled ahead" in log.text


def test_with_jit_disabled_only_a_kernel_compiled_ahead_is_built(
    operator, aot_dir, kernel_cache, compiles, monkeypatch
):
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    with pytest.raises(RuntimeError, match="kernel 000000a1 has no artifact to load, and AKLR_DISABLE_JIT"):
        build(kernel)
    assert not compiles and not any(kernel_cache.iterdir())
    directory = put_artifact(aot_dir, kernel)
    assert build(kernel) == directory


def test_a_kernel_of_other_code_than_the_artifacts_is_compiled_just_in_time(
    operator, aot_dir, kernel_cache, compiles
):
    put_artifact(aot_dir, Kernel.from_json("000000a1", operator, kernel_file([workload(4)])))
    changed = Kernel.from_json("000000a1", operator, kernel_file([workload(4)], source="#\n"))
    directory = build(changed)
    assert directory.parent == kernel_cache and compiles == [directory]


def test_a_kernel_is_loaded_from_the_artifact_of_its_arch(operator, aot_dir, compiles):
    data = kernel_file([workload(4)])
    kernels = [Kernel.from_json("000000a1", operator, data | {"arch": arch}) for arch in Arch]
    for kernel in kernels:
        put_artifact(aot_dir, kernel)
    assert [build(kernel).relative_to(aot_dir).parts[0] for kernel in kernels] == list(Arch)


@pytest.mark.parametrize("changed", ["torch", "hip", "triton", "flydsl"])
def test_a_kernel_whose_artifact_is_of_other_versions_is_compiled_just_in_time_and_one_warning_says_why(
    operator, aot_dir, kernel_cache, compiles, log, changed
):
    for source in ("#\n", "##\n"):
        kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)], source))
        put_artifact(aot_dir, kernel, **{changed: "0.0.2"})  # a version no other test warns of
        assert build(kernel).parent == kernel_cache
    (warning,) = [record for record in log.records if record.levelname == "WARNING"]
    assert warning.message.startswith("kernels compiled ahead are not used: of ")
    assert f"'{changed}': '0.0.2'" in warning.message


@pytest.mark.parametrize("file", [hip_kernel_file, asm_kernel_file])
def test_a_kernel_whose_artifact_lacks_its_compiled_code_is_compiled_just_in_time_and_not_into_it(
    operator, aot_dir, kernel_cache, monkeypatch, log, file
):
    data = file([workload(4)])
    data["sources"]["other"] = "code no other test loads: a process loads a hip library of one code once"
    kernel = Kernel.from_json("000000a1", operator, data)
    done = []

    class Noted(type(BUILDERS[kernel.language])):
        """The language's own Builder, but for what is in the cache, which needs no compiler."""

        def compile(self, kernel, directory):
            done.append(("compile", directory))

        def load(self, kernel, directory):
            done.append(("load", directory))
            return directory if directory.parent == kernel_cache else super().load(kernel, directory)

    monkeypatch.setitem(BUILDERS, kernel.language, Noted())
    artifact = put_artifact(aot_dir, kernel)
    cached = build(kernel)
    assert cached.parent == kernel_cache
    assert done == [("load", artifact), ("compile", cached), ("load", cached)]
    assert files_in(artifact) == set(kernel.sources)
    assert "kernel 000000a1 is compiled ahead, but does not load: " in log.text


def test_a_hip_kernel_loaded_in_this_process_is_not_compiled_again_where_its_library_is_gone(
    operator, aot_dir, kernel_cache, monkeypatch
):
    kernel = Kernel.from_json("000000a1", operator, hip_kernel_file([workload(4)]))
    builder = HipBuilder()
    monkeypatch.setitem(BUILDERS, "hip", builder)
    monkeypatch.setattr(builder, "_op", lambda library, kernel: library)
    monkeypatch.setattr(builder, "_run_hipcc", lambda name, kernel, directory: directory.mkdir())
    library = build(kernel)
    shutil.rmtree(kernel_cache / library.parent.parent.name)
    assert build(kernel) == library
    assert not library.parent.exists()  # nor marked as compiled, for other processes to trust


@pytest.mark.parametrize("manifest", [None, "{"])
def test_a_kernel_is_compiled_just_in_time_where_the_manifest_cannot_be_read(
    operator, aot_dir, kernel_cache, compiles, log, manifest
):
    kernel = Kernel.from_json("000000a1", operator, kernel_file([workload(4)]))
    put_artifact(aot_dir, kernel)
    (aot_dir / kernel.arch / "manifest.json").unlink()
    if manifest is not None:
        (aot_dir / kernel.arch / "manifest.json").write_text(manifest)
    directory = build(kernel)
    assert directory.parent == kernel_cache and compiles == [directory]
    assert "kernel 000000a1 is compiled ahead, but does not load: " in log.text


# ---- making artifacts ----


def test_kernel_files_of_one_code_are_compiled_into_one_artifact(operator, aot_dir, fake_hip):
    one = put_kernel(operator, "000000b1", hip())
    same = put_kernel(operator, "000000b2", hip() | {"workloads": [workload(5)]})
    assert build_ahead([one, same], here(), aot_dir) == 1
    artifact = artifact_path(read_kernel(one)[0])
    assert files_in(aot_dir) == {
        f"{here()}/manifest.json",
        f"{artifact}/kernel.hip",
        f"{artifact}/key/aklr_hip.so",
    }


@pytest.mark.parametrize(
    ("source", "raises", "said"),
    [
        ("raise RuntimeError('invalid instruction')", RuntimeError, "invalid instruction"),
        ("import os; os.abort()", BrokenProcessPool, "terminated abruptly"),
    ],
)
def test_a_code_that_fails_stops_the_build_which_names_it_and_leaves_no_manifest(
    operator, aot_dir, fake_hip, tmp_path, source, raises, said
):
    good = put_kernel(operator, "000000b1", hip())
    build_ahead([good], here(), aot_dir)
    bad = put_kernel(operator, "000000b2", hip(source))
    begun = tmp_path / "begun"
    begun.mkdir()
    waiting = [
        put_kernel(operator, f"000000c{i}", hip(COMPILES + f"open({str(begun / str(i))!r}, 'w')\n"))
        for i in range(8)
    ]
    with pytest.raises(raises, match=said) as raised:
        build_ahead([bad, *waiting], here(), aot_dir, workers=1)
    assert raised.value.__notes__ == ["compiling 000000b2"]
    assert len(list(begun.iterdir())) < len(waiting)  # the pool may have taken a few already
    assert not (aot_dir / here() / "manifest.json").exists()


def test_an_interrupted_build_begins_no_other_code(operator, aot_dir, fake_hip, monkeypatch):
    def interrupted(compiling):
        raise KeyboardInterrupt

    monkeypatch.setattr(aot, "as_completed", interrupted)
    files = [put_kernel(operator, f"000000c{i}", hip(COMPILES + f"# {i}\n")) for i in range(8)]
    with pytest.raises(KeyboardInterrupt):
        build_ahead(files, here(), aot_dir, workers=1)
    assert len(list((aot_dir / here()).iterdir())) < len(files)  # the pool may have taken a few already


def test_a_build_replaces_its_archs_artifacts_and_leaves_the_other_archs(operator, aot_dir, fake_hip):
    old = put_kernel(operator, "000000b1", hip())
    new = put_kernel(operator, "000000b2", hip(COMPILES + "#\n"))
    other = put_kernel(operator, "000000b3", hip(arch=another_arch()))
    build_ahead([other], another_arch(), aot_dir)
    others = files_in(aot_dir / another_arch())
    build_ahead([old], here(), aot_dir)
    assert (aot_dir / artifact_path(read_kernel(old)[0])).is_dir()
    build_ahead([new], here(), aot_dir)
    left = {path.name for path in (aot_dir / here()).iterdir()}
    assert left == {"manifest.json", artifact_path(read_kernel(new)[0]).name}
    assert files_in(aot_dir / another_arch()) == others


def test_kernels_that_cannot_be_compiled_ahead_are_left_out(operator, aot_dir, fake_hip, log):
    kernels = [
        kernel_file([workload(4)]),  # no precompile
        kernel_file([workload(4)]) | {"language": "flydsl", "requires": {"flydsl": ">=0"}},
        hip(arch=another_arch()),
        hip() | {"requires": {"hip": ">=99"}},
    ]
    files = [put_kernel(operator, f"000000b{i}", kernel) for i, kernel in enumerate(kernels)]
    assert build_ahead(files, here(), aot_dir) == 0
    assert files_in(aot_dir) == {f"{here()}/manifest.json"}
    (warning,) = [record.message for record in log.records if record.levelname == "WARNING"]
    assert warning.startswith("kernel 000000b3 is not compiled ahead: ") and "is not >=99" in warning


def test_a_build_logs_the_seconds_of_each_code_where_asked_to(
    operator, aot_dir, fake_hip, monkeypatch, tmp_path
):
    log = tmp_path / "builds.jsonl"
    monkeypatch.setenv("AKLR_BUILD_LOG", str(log))
    monkeypatch.setenv("AKLR_DISABLE_JIT", "1")  # which is not for compiling ahead
    files = [put_kernel(operator, f"000000b{i}", hip()) for i in range(2)]  # of one code
    build_ahead(files, here(), aot_dir)
    build_ahead(files, here(), aot_dir)
    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["kernels"] for line in lines] == [["000000b0", "000000b1"]] * 2
    assert all(line["seconds"] >= 0 for line in lines)


def test_the_command_tells_what_was_built_and_raises_where_a_kernel_fails(
    operator, aot_dir, fake_hip, monkeypatch, capsys
):
    file = put_kernel(operator, "000000b1", hip())
    monkeypatch.setattr(sys, "argv", ["aklr", "aot", "build", "--arch", here(), "--kernels", str(file)])
    assert main() == 0
    assert f"1 codes compiled into {aot_dir / here()}" in capsys.readouterr().out
    put_kernel(operator, "000000b1", hip("raise ValueError('no such instruction')"))
    with pytest.raises(ValueError, match="no such instruction"):
        main()


@pytest.mark.parametrize("arch", list(Arch))
@pytest.mark.parametrize(
    "file",
    [pytest.param(hip_kernel_file, marks=needs_hip), pytest.param(asm_kernel_file, marks=needs_asm)],
)
def test_a_real_kernel_compiled_ahead_is_loaded_and_not_compiled_again(
    operator, aot_dir, kernel_cache, file, arch
):
    data = file([workload(4)]) | {"arch": arch}
    # code of this test and arch alone: a process loads a hip library of one code once
    data["sources"] = {
        name: source.replace(here(), arch) + ("" if name.endswith(".py") else f"\n// ahead for {arch}\n")
        for name, source in data["sources"].items()
    }
    path = put_kernel(operator, "000000b1", data)
    assert build_ahead([path], arch, aot_dir) == 1
    leave_what_a_wheel_has(aot_dir)
    before = files_in(aot_dir)
    run = build(Kernel.from_json("000000b1", operator, data))
    assert str(inspect.signature(run)) == "(a, b, negate=False)"
    assert files_in(aot_dir) == before and not any(kernel_cache.iterdir())
    if torch.cuda.is_available() and arch == here():
        a, b = call(4)
        assert torch.equal(run(a, b), a + b)


@pytest.mark.parametrize(
    "language", [pytest.param("triton", marks=needs_triton), pytest.param("flydsl", marks=needs_flydsl)]
)
def test_an_artifact_has_none_of_the_files_that_only_compiling_needs(operator, aot_dir, language):
    data = {"triton": triton_file, "flydsl": flydsl_file}[language]([4])
    build_ahead([put_kernel(operator, "000000b1", data)], here(), aot_dir)
    (artifact,) = (path for path in (aot_dir / here()).iterdir() if path.is_dir())
    assert files_in(artifact / "cache")
    assert not [name for name in files_in(artifact) if name.endswith((".lock", ".source"))]
    assert {path.name for path in artifact.iterdir()} - {"__pycache__"} == {"kernel.py", "cache"}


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
    """Triton as in a process of its own, for no GPU: its cache, empty, which this gives."""
    pytest.importorskip("triton")
    from triton.runtime.driver import driver

    directory = tmp_path_factory.mktemp("triton")
    monkeypatch.setenv("TRITON_CACHE_DIR", str(directory))
    monkeypatch.setattr(driver, "_active", None)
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
    assert build_ahead([put_kernel(operator, "000000b1", data)], Arch(data["arch"]), out) == 1
    aot._set_triton_driver(data["arch"])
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
    leave_what_a_wheel_has(aot_dir)
    hits = listen(monkeypatch)
    run = build(kernel)
    for rows in (4, 8):
        a, b = cpu_call(rows)
        assert torch.equal(run(a, b), a + b)
    assert hits == [True, True]
    assert str(inspect.signature(run)) == "(a, b, negate=False)"


@needs_triton
def test_the_workloads_of_all_files_of_one_code_are_compiled(operator, aot_dir, triton_cache):
    files = [
        put_kernel(operator, kernel_id, triton_file([m]))
        for kernel_id, m in {"000000b1": 4, "000000b2": 8}.items()
    ]
    assert build_ahead(files, here(), aot_dir) == 1
    assert len(list((aot_dir / here()).glob("*/cache/*/*.hsaco"))) == 2


@needs_triton
@pytest.mark.parametrize(
    ("precompile", "raises", "said"),
    [
        ("compiles_nothing", RuntimeError, "compiles_nothing compiles nothing"),
        ("launches", AttributeError, "launcher_cls"),
    ],
)
def test_a_precompile_that_compiles_nothing_or_launches_fails(operator, aot_dir, precompile, raises, said):
    file = put_kernel(operator, "000000b1", triton_file([4], precompile))
    with pytest.raises(raises, match=said):
        build_ahead([file], here(), aot_dir)


@needs_triton
def test_a_triton_version_not_compiled_ahead_is_compiled_just_in_time(
    operator, aot_dir, triton_cache, monkeypatch
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    hits = listen(monkeypatch)
    run = build(kernel)
    run(*cpu_call(4))
    run(*cpu_call(8))
    assert hits == [True, False]


@needs_triton
def test_a_triton_version_whose_code_object_is_missing_is_compiled_just_in_time_once(
    operator, aot_dir, triton_cache, monkeypatch
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    (code_object,) = aot_dir.rglob("*.hsaco")
    code_object.unlink()
    hits = listen(monkeypatch)
    a, b = cpu_call(4)
    for _ in range(2):  # the second as in another process
        assert torch.equal(build(kernel)(a, b), a + b)
        _unload(f"_aklr_{artifact_path(kernel).name}")
    assert hits == [False, True]


@needs_triton
def test_a_triton_version_in_the_cache_is_left_as_it_is_and_one_that_is_broken_is_made_anew(
    operator, aot_dir, triton_cache, tmp_path
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    (group,) = (aot_dir / artifact_path(kernel) / "cache").glob("*/__grp__*")
    linked = triton_cache / group.parent.name / group.name
    linked.parent.mkdir()
    code_object = linked.with_name("add.hsaco")
    code_object.touch()
    just_in_time = json.dumps({"child_paths": {"add.hsaco": str(code_object)}})
    linked.write_text(just_in_time)
    build(kernel)
    assert linked.read_text() == just_in_time
    dangling = json.dumps({"child_paths": {"add.hsaco": str(tmp_path / "removed.hsaco")}})
    for broken in ("half of a gro", dangling):
        linked.write_text(broken)
        build(kernel)
        paths = json.loads(linked.read_text())["child_paths"].values()
        assert {Path(path).parent for path in paths} == {group.parent}


@needs_triton
def test_processes_linking_at_once_leave_every_group_whole(triton_cache, tmp_path):
    for i in range(50):
        (tmp_path / f"KEY{i}").mkdir()
        (tmp_path / f"KEY{i}" / "add.hsaco").touch()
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


# ---- flydsl ----


@pytest.fixture
def flydsl_cache(monkeypatch, tmp_path_factory, no_kernels_loaded):
    """FlyDSL as in a process of its own that compiles for the arch here without a GPU: its cache, empty,
    which this gives.
    """
    pytest.importorskip("flydsl")
    from flydsl.compiler.jit_function import _flydsl_key_cached

    _flydsl_key_cached.cache_clear()  # part of the keys: in some versions of the arch it was first asked for
    directory = tmp_path_factory.mktemp("flydsl")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(directory))
    monkeypatch.setenv("FLYDSL_GPU_ARCH", here())
    monkeypatch.setenv("COMPILE_ONLY", "1")
    monkeypatch.delenv("ARCH", raising=False)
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
    assert build_ahead([put_kernel(operator, "000000b1", data)], Arch(data["arch"]), out) == 1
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
    leave_what_a_wheel_has(aot_dir)
    monkeypatch.setenv("FLYDSL_GPU_ARCH", arch)
    run = build(kernel)
    for rows in (4, 8):
        a, b = cpu_call(rows)
        assert torch.equal(run(a, b), a + b)
    assert not flydsl_compiles
    assert versions_in(flydsl_cache) == versions_in(aot_dir / artifact_path(kernel) / "cache")
    assert str(inspect.signature(run)) == "(a, b, negate=False)"


@needs_flydsl
def test_a_flydsl_kernel_is_compiled_for_its_arch_whatever_the_environment_names(
    operator, aot_dir, monkeypatch
):
    for name in ("ARCH", "FLYDSL_GPU_ARCH", "HSA_OVERRIDE_GFX_VERSION"):
        monkeypatch.setenv(name, another_arch())
    flydsl_ahead(operator, aot_dir, [4])
    (version,) = aot_dir.rglob("*.pkl")
    module = pickle.loads(version.read_bytes())._ir_text  # as MLIR's text, which names the GPU
    assert f'chip = "{here()}"' in module and f'chip = "{another_arch()}"' not in module


@needs_flydsl
def test_a_flydsl_version_compiled_ahead_can_be_read_by_other_users(operator, aot_dir):
    flydsl_ahead(operator, aot_dir, [4])
    (version,) = aot_dir.rglob("*.pkl")
    assert version.stat().st_mode & 0o777 == 0o644


@needs_flydsl
def test_a_flydsl_precompile_that_compiles_nothing_fails(operator, aot_dir):
    file = put_kernel(operator, "000000b1", flydsl_file([4], "compiles_nothing"))
    with pytest.raises(RuntimeError, match="compiles_nothing compiles nothing"):
        build_ahead([file], here(), aot_dir)


@needs_flydsl
def test_a_flydsl_precompile_that_asks_for_a_launch_only_compiles(operator, aot_dir):
    file = put_kernel(operator, "000000b1", flydsl_file([4], "launches"))
    assert build_ahead([file], here(), aot_dir) == 1


@needs_flydsl
def test_a_flydsl_version_not_compiled_ahead_is_compiled_just_in_time(
    operator, aot_dir, flydsl_cache, flydsl_compiles
):
    run = build(flydsl_ahead(operator, aot_dir, [4]))
    run(*cpu_call(4))
    assert not flydsl_compiles
    run(*cpu_call(8))
    assert flydsl_compiles == ["add"]


@needs_flydsl
def test_a_flydsl_version_in_the_cache_is_left_as_it_is_and_a_dead_link_is_made_anew(
    operator, aot_dir, flydsl_cache, tmp_path
):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    cache = aot_dir / artifact_path(kernel) / "cache"
    (version,) = versions_in(cache)
    linked = flydsl_cache / version
    linked.parent.mkdir()
    linked.write_text("compiled just in time")
    build(kernel)
    assert linked.read_text() == "compiled just in time"
    linked.unlink()
    linked.symlink_to(tmp_path / "removed.pkl")
    build(kernel)
    assert linked.resolve() == (cache / version).resolve()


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

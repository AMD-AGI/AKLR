# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kernels compiled ahead: which artifact build loads, what it does without one, and making artifacts."""

import importlib
import inspect
import json
import logging
import pickle
import re
import shutil
import sys
import tomllib
import types
from concurrent.futures.process import BrokenProcessPool
from fnmatch import fnmatch
from importlib import metadata
from pathlib import Path
from typing import Any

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
from aklr.evaluation.tasks.correctness import CorrectnessTask
from tests.fake_op.kernels import (
    another_arch,
    asm_kernel_file,
    call,
    dist_workload,
    here,
    hip_kernel_file,
    kernel_file,
    workload,
    write,
)
from tests.machine import needs_asm, needs_emulator, needs_flydsl, needs_gpu, needs_hip, needs_triton

# A triton kernel whose run compiles and launches nothing, so that it runs on any machine; and other entries.
# Each number of rows is a version of its own.
TRITON_SOURCE = """import atexit
import os

import torch
import torch.distributed as dist
import triton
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


def branches_on_values(a, b, negate=False):
    compiles(a, b)
    if a.sum():
        compiles(b, a)


def hides_that_it_reads_a_value(a, b, negate=False):
    compiles(a, b)
    try:
        return int(a.sum())
    except Exception:
        return 0


def asks_the_gpu(a, b, negate=False):
    y = torch.empty(a.shape, device="cuda")
    torch.cuda.current_stream(torch.cuda.current_device())
    assert a.is_cuda and y.data_ptr() not in (a.data_ptr(), b.data_ptr())
    assert a[1:].data_ptr() == a.data_ptr() + 32
    add[(1,)](a, b, y, a.numel(), a.shape[0])


def goes_by_a_mark(a, b, negate=False):
    if a.marked:
        compiles(a, b)


def has_torch_compute(a, b, negate=False):
    large = torch.empty((8192, 8192), device=a.device)
    product = torch.empty_like(large)
    torch.matmul(large, large.t(), out=product)
    assert (large @ product).add_(1).shape == large.shape
    compiles(a, b)


def is_not_to_be_waited_for(a, b, negate=False):
    compiles(a, b)
    atexit.register(os._exit, 1)  # as HIP waits at exit for what still runs, for hours where emulated


def of_several_gpus(x):
    ranks = [None] * dist.get_world_size()
    dist.all_gather_object(ranks, dist.get_rank())
    dist.all_reduce(torch.ones(1))
    assert ranks == list(range(len(ranks))) and torch.cuda.current_device() == dist.get_rank()
    add[(1,)](x, x, x, x.numel(), len(ranks))


def run(a, b, negate=False):
    compiles(a, b)
    return -(a + b) if negate else a + b
"""
# A flydsl kernel as TRITON_SOURCE is one of triton. Each number of rows is a version of its own.
FLYDSL_SOURCE = """import flydsl.compiler as flyc
import flydsl.expr as fx
import torch


@flyc.kernel
def add_kernel(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, rows: fx.Constexpr[int]):
    i = fx.block_idx.x * 64 + fx.thread_idx.x
    y[i] = a[i] + b[i] * float(rows)


@flyc.jit
def add(a: fx.Tensor, b: fx.Tensor, y: fx.Tensor, rows: fx.Constexpr[int], stream: fx.Stream):
    add_kernel(a, b, y, rows).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


@flyc.kernel
def add_at_kernel(a: fx.Int64, b: fx.Int64, y: fx.Int64, rows: fx.Int32):
    pointer = fx.PointerType.get(fx.Int32.ir_type, fx.AddressSpace.Global, 4)
    fx.ptr_store(fx.Int32(1), fx.inttoptr(pointer, y))  # y is 0: launched, it faults


@flyc.jit
def add_at(a: fx.Int64, b: fx.Int64, y: fx.Int64, rows: fx.Int32, stream: fx.Stream):
    add_at_kernel(a, b, y, rows).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def compiles(a, b, negate=False):
    flyc.compile(add, a.view(-1), b.view(-1), a.view(-1), a.shape[0], fx.Stream(None))


def compiles_nothing(a, b, negate=False):
    pass


def launches(a, b, negate=False):
    add(a.view(-1), b.view(-1), a.view(-1), a.shape[0], fx.Stream(None))


def calls_what_it_compiled(a, b, negate=False):
    args = (a.view(-1), b.view(-1), a.view(-1), a.shape[0], fx.Stream(torch.cuda.current_stream()))
    flyc.compile(add, *args)(*args)


def calls_what_compile_only_gave(a, b, negate=False):
    zeros = (0,) * 4
    launch = flyc.compile(add_at, *zeros, fx.Stream(None), compile_only=True)
    launch(a.data_ptr(), b.data_ptr(), 0, a.shape[0], fx.Stream(torch.cuda.current_stream()))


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
# as FAKE_BUILDER: marks the tensors the operator's initializer makes
MARKING = """

class Marking(Sum.initializer):
    def generate(self, workload, seed):
        groups = super().generate(workload, seed)
        for group in groups:
            group["a"].marked = True
        return groups


Sum.initializer = Marking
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


def build_ahead(files: list[Path], arch: Arch, out: Path, **options: Any) -> int:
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
def test_a_code_that_fails_stops_the_build_which_names_it_and_leaves_the_artifacts_as_they_were(
    operator, aot_dir, fake_hip, tmp_path, source, raises, said
):
    good = put_kernel(operator, "000000b1", hip())
    build_ahead([good], here(), aot_dir)
    built = files_in(aot_dir)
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
    assert files_in(aot_dir) == built and len(list(aot_dir.iterdir())) == 1


def test_an_interrupted_build_begins_no_other_code(operator, aot_dir, fake_hip, monkeypatch, tmp_path):
    def interrupted(compiling):
        raise KeyboardInterrupt

    monkeypatch.setattr(aot, "as_completed", interrupted)
    files = [
        put_kernel(operator, f"000000c{i}", hip(COMPILES + f"open({str(tmp_path / str(i))!r}, 'w')\n"))
        for i in range(8)
    ]
    with pytest.raises(KeyboardInterrupt):
        build_ahead(files, here(), aot_dir, workers=1)
    assert not any(aot_dir.iterdir())
    assert not (tmp_path / "7").exists()  # the pool may have taken the first few already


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
        hip(arch=another_arch()),
        hip() | {"requires": {"hip": ">=99"}},
    ]
    files = [put_kernel(operator, f"000000b{i}", kernel) for i, kernel in enumerate(kernels)]
    assert build_ahead(files, here(), aot_dir) == 0
    assert files_in(aot_dir) == {f"{here()}/manifest.json"}
    (unmet,) = [record.message for record in log.records if record.levelname == "WARNING"]
    assert unmet.startswith("kernel 000000b1 is not compiled ahead: ") and "is not >=99" in unmet


@pytest.mark.parametrize(("sizes", "each"), [((3, 9), range(3, 10)), ((1, 64), range(1, 65)), ((1, 65), ())])
def test_a_range_is_compiled_at_every_size_unless_it_has_too_many(operator, sizes, each):
    parts = list(aot._each_size(operator.workload_from_json(workload(sizes)), operator))
    assert [part.to_json() for part in parts] == [workload(size) for size in each]


def test_with_jit_disabled_a_kernel_that_cannot_be_compiled_ahead_is_refused(operator, aot_dir, fake_hip):
    file = put_kernel(operator, "000000b1", hip())
    assert build_ahead([file], here(), aot_dir, disable_jit=True) == 1
    left = put_kernel(operator, "000000b2", hip() | {"requires": {"hip": ">=99"}})
    built = files_in(aot_dir)
    with pytest.raises(ValueError, match=r"cannot be compiled ahead: 000000b2$"):
        build_ahead([file, left], here(), aot_dir, disable_jit=True)
    assert files_in(aot_dir) == built


def test_with_jit_disabled_the_kernels_of_other_archs_are_not_refused(operator, aot_dir, fake_hip):
    files = [
        put_kernel(operator, f"000000b{i}", hip(arch=arch)) for i, arch in enumerate((here(), another_arch()))
    ]
    assert build_ahead(files, here(), aot_dir, disable_jit=True) == 1


def test_a_build_replaces_artifacts_it_cannot_delete_file_by_file(operator, aot_dir, fake_hip):
    old = put_kernel(operator, "000000b1", hip())
    build_ahead([old], here(), aot_dir)
    (aot_dir / artifact_path(read_kernel(old)[0])).chmod(0o555)
    new = put_kernel(operator, "000000b2", hip(COMPILES + "#\n"))
    build_ahead([new], here(), aot_dir)
    left = {path.name for path in (aot_dir / here()).iterdir()}
    assert left == {"manifest.json", artifact_path(read_kernel(new)[0]).name}
    assert len(list(aot_dir.iterdir())) == 1


def test_a_build_logs_the_seconds_of_each_code(operator, aot_dir, fake_hip, log):
    files = [put_kernel(operator, f"000000b{i}", hip()) for i in range(2)]  # of one code
    build_ahead(files, here(), aot_dir)
    assert re.search(r"kernels 000000b0, 000000b1 are compiled in \d+\.\d s", log.text)


def test_the_command_tells_what_was_built_and_raises_where_a_kernel_fails(
    operator, aot_dir, fake_hip, monkeypatch, capsys
):
    file = put_kernel(operator, "000000b1", hip())
    options = ["--kernels", str(file), "--disable-jit"]
    monkeypatch.setattr(sys, "argv", ["aklr", "build", "--arch", here(), *options])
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
@needs_emulator
def test_an_artifact_has_none_of_the_files_that_only_compiling_needs(operator, aot_dir, language):
    data = {"triton": triton_file, "flydsl": flydsl_file}[language]([4])
    build_ahead([put_kernel(operator, "000000b1", data)], here(), aot_dir)
    (artifact,) = (path for path in (aot_dir / here()).iterdir() if path.is_dir())
    assert files_in(artifact / "cache")
    assert not [name for name in files_in(artifact) if name.endswith((".lock", ".source", ".so"))]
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


def skip_without_torch_for(arch: str) -> None:
    """Skips the test where torch comes without its own code for the arch, which an entry may run."""
    prefix = "amd-torch-device-"
    names = [found.name for found in metadata.distributions()]
    archs = {name.removeprefix(prefix) for name in names if name.startswith(prefix)}
    if archs and arch not in archs:
        pytest.skip(f"torch has no code for {arch}")


def triton_file(rows: list, entry: str = "run", arch: Arch | None = None) -> dict:
    """A kernel file's JSON of TRITON_SOURCE, with a workload per number of rows."""
    skip_without_torch_for(arch or here())
    return kernel_file([workload(m) for m in rows], TRITON_SOURCE) | {
        "arch": arch or here(),
        "entry": f"kernel.py::{entry}",
    }


def set_triton_driver(arch: str) -> None:
    """Has Triton compile for the arch in this process, without a GPU of it, and launch nothing."""
    from triton.backends.amd.driver import HIPDriver
    from triton.backends.compiler import GPUTarget
    from triton.runtime.driver import driver

    class CompilingDriver(HIPDriver):
        def __init__(self) -> None:
            self.utils = types.SimpleNamespace(  # in place of HIPUtils, which loads the HIP runtime
                get_device_properties=lambda device: {"max_shared_mem": sys.maxsize},
                # module, function, registers, spills, most threads
                load_binary=lambda *binary: (None, None, 0, 0, sys.maxsize),
                unload_module=lambda module: None,
            )
            self.launcher_cls = lambda source, metadata: lambda *launch: None

        def get_current_target(self) -> GPUTarget:
            return GPUTarget("hip", str(arch), 64)

        def get_current_device(self) -> int:
            return 0

        def get_current_stream(self, device: int) -> int:
            return 0

    driver.set_active(CompilingDriver())


def compiled_ahead(operator, out: Path, rows: list, arch: Arch | None = None) -> Kernel:
    """The kernel of triton_file, its artifact in out, and Triton compiling for its arch in this process."""
    data = triton_file(rows, arch=arch)
    assert build_ahead([put_kernel(operator, "000000b1", data)], Arch(data["arch"]), out) == 1
    set_triton_driver(data["arch"])
    return Kernel.from_json("000000b1", operator, data)


def listen(monkeypatch) -> list[bool]:
    """Whether each version Triton asks for from now on was compiled: ahead, or before into its cache."""
    from triton import knobs

    hits = []
    monkeypatch.setattr(knobs.compilation, "listener", lambda **kwargs: hits.append(kwargs["cache_hit"]))
    return hits


def cpu_call(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ones(rows, 8), torch.ones(rows, 8)


@needs_triton
@needs_emulator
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
    assert not files_in(triton_cache)
    assert str(inspect.signature(run)) == "(a, b, negate=False)"


@needs_triton
@needs_emulator
def test_the_workloads_of_all_files_of_one_code_are_compiled(operator, aot_dir, triton_cache):
    files = [
        put_kernel(operator, kernel_id, triton_file([m]))
        for kernel_id, m in {"000000b1": 4, "000000b2": 8}.items()
    ]
    assert build_ahead(files, here(), aot_dir) == 1
    assert len(list((aot_dir / here()).glob("*/cache/*/*.hsaco"))) == 2


@needs_triton
@needs_emulator
@pytest.mark.parametrize(
    ("entry", "said"),
    [
        ("compiles_nothing", "compiles_nothing compiles nothing"),
        ("branches_on_values", "reads a tensor's values"),
        ("hides_that_it_reads_a_value", "reads a tensor's values"),
    ],
)
def test_an_entry_that_compiles_nothing_or_reads_values_fails(operator, aot_dir, entry, said):
    file = put_kernel(operator, "000000b1", triton_file([4], entry))
    with pytest.raises(RuntimeError, match=said):
        build_ahead([file], here(), aot_dir)


@needs_triton
@needs_emulator
def test_what_a_triton_entry_launches_is_compiled_as_a_warmup_is_with_no_gpu(operator, aot_dir):
    entries = ("launches", "compiles", "asks_the_gpu", "has_torch_compute")
    files = [put_kernel(operator, f"000000b{i}", triton_file([4], entry)) for i, entry in enumerate(entries)]
    assert build_ahead(files, here(), aot_dir) == len(entries)
    keys = [path.parent.name for path in (aot_dir / here()).glob("*/cache/*/*.hsaco")]
    assert len(keys) == len(entries) and len(set(keys)) == 1


@needs_triton
@needs_emulator
def test_a_build_does_not_wait_for_what_an_entry_left_running(operator, aot_dir):
    file = put_kernel(operator, "000000b1", triton_file([4], "is_not_to_be_waited_for"))
    assert build_ahead([file], here(), aot_dir) == 1


@needs_triton
@needs_emulator
def test_a_kernel_of_several_gpus_is_compiled_by_a_call_on_each(dist_operator, aot_dir):
    skip_without_torch_for(here())
    file = kernel_file([dist_workload(2), dist_workload(3)], TRITON_SOURCE)
    path = put_kernel(dist_operator, "000000e1", file | {"entry": "kernel.py::of_several_gpus"})
    assert build_ahead([path], here(), aot_dir) == 1
    assert len(list(aot_dir.rglob("*.hsaco"))) == 2  # one for each number of GPUs, whatever the rank


@needs_triton
@needs_emulator
def test_an_entry_gets_the_marks_of_its_tensors(operator, aot_dir):
    with open(inspect.getfile(operator), "a") as file:
        file.write(MARKING)
    file = put_kernel(operator, "000000b1", triton_file([4], "goes_by_a_mark"))
    assert build_ahead([file], here(), aot_dir) == 1


@needs_triton
@needs_emulator
@needs_gpu
def test_correctness_fails_a_kernel_that_compiles_a_version_its_artifact_lacks(
    operator, aot_dir, no_kernels_loaded
):
    chosen = TRITON_SOURCE.replace("def run(", "def other(").replace(
        "import torch\n", "import os\nimport torch\n"
    ) + (
        "\n\ndef run(a, b, negate=False):\n"
        "    add.warmup(a, b, a, a.numel(), 1 + ('ROCJITSU_RUNTIME_DIR' in os.environ), grid=(1,))\n"
        "    return -(a + b) if negate else a + b\n"
    )
    files = [triton_file([4]), triton_file([4]) | {"sources": {"kernel.py": chosen}}]
    paths = [put_kernel(operator, f"000000b{i}", file) for i, file in enumerate(files)]
    build_ahead(paths, here(), aot_dir)
    with torch.device("cuda"):
        of_kernels = [CorrectnessTask().run(read_kernel(path)[0], operator, [0]) for path in paths]
    (right,), (other,) = of_kernels
    assert right.passed
    assert not other.passed and "compiles 1 versions that its artifact lacks" in other.reason


@needs_triton
@needs_emulator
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
@needs_emulator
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
@needs_emulator
def test_a_triton_version_that_does_not_load_is_compiled_just_in_time(
    operator, aot_dir, triton_cache, monkeypatch, log
):
    kernel = compiled_ahead(operator, aot_dir, [4])
    (metadata,) = (aot_dir / artifact_path(kernel) / "cache").rglob("*.json")
    metadata.write_text(metadata.read_text()[:20])
    hits = listen(monkeypatch)
    a, b = cpu_call(4)
    assert torch.equal(build(kernel)(a, b), a + b)
    assert hits == [False]
    assert f"{metadata.parent} is compiled ahead, but does not load: " in log.text


@needs_triton
@needs_emulator
def test_a_triton_version_is_found_after_the_cache_moves_and_where_it_cannot_be_written(
    operator, aot_dir, triton_cache, monkeypatch, tmp_path
):
    kernel = compiled_ahead(operator, aot_dir, [4, 8])
    hits = listen(monkeypatch)
    run = build(kernel)
    run(*cpu_call(4))
    (tmp_path / "file").touch()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "file" / "cache"))  # no directory can be made there
    a, b = cpu_call(8)
    assert torch.equal(run(a, b), a + b)
    assert hits == [True, True]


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


def flydsl_file(rows: list, entry: str = "run", arch: Arch | None = None) -> dict:
    """A kernel file's JSON of FLYDSL_SOURCE, with a workload per number of rows."""
    skip_without_torch_for(arch or here())
    return kernel_file([workload(m) for m in rows], FLYDSL_SOURCE) | {
        "arch": arch or here(),
        "language": "flydsl",
        "requires": {"flydsl": ">=0.3.2"},
        "entry": f"kernel.py::{entry}",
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
@needs_emulator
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
    assert not files_in(flydsl_cache)
    assert str(inspect.signature(run)) == "(a, b, negate=False)"


@needs_flydsl
@needs_emulator
def test_a_flydsl_kernel_is_compiled_for_its_arch_whatever_the_environment_names(
    operator, aot_dir, monkeypatch
):
    for name in ("ARCH", "FLYDSL_GPU_ARCH", "HSA_OVERRIDE_GFX_VERSION"):
        monkeypatch.setenv(name, another_arch())
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "7")
    flydsl_ahead(operator, aot_dir, [4])
    (version,) = aot_dir.rglob("*.pkl")
    module = pickle.loads(version.read_bytes())._ir_text  # as MLIR's text, which names the GPU
    assert f'chip = "{here()}"' in module and f'chip = "{another_arch()}"' not in module


@needs_flydsl
@needs_emulator
def test_a_flydsl_entry_that_compiles_nothing_fails(operator, aot_dir):
    file = put_kernel(operator, "000000b1", flydsl_file([4], "compiles_nothing"))
    with pytest.raises(RuntimeError, match="compiles_nothing compiles nothing"):
        build_ahead([file], here(), aot_dir)


@needs_flydsl
@needs_emulator
@pytest.mark.parametrize(
    "entry",
    [
        "launches",
        "calls_what_it_compiled",
        pytest.param(
            "calls_what_compile_only_gave",
            marks=pytest.mark.skipif(
                bool(versions.unsatisfied_requirements({"flydsl": ">=0.5.1"})),
                reason="needs its compile_only",
            ),
        ),
    ],
)
def test_what_a_flydsl_entry_launches_is_only_compiled(operator, aot_dir, entry):
    file = put_kernel(operator, "000000b1", flydsl_file([4], entry))
    assert build_ahead([file], here(), aot_dir) == 1


@needs_flydsl
@needs_emulator
def test_a_flydsl_version_not_compiled_ahead_is_compiled_just_in_time(
    operator, aot_dir, flydsl_cache, flydsl_compiles
):
    run = build(flydsl_ahead(operator, aot_dir, [4]))
    run(*cpu_call(4))
    assert not flydsl_compiles
    run(*cpu_call(8))
    assert flydsl_compiles == ["add"]


@needs_flydsl
@needs_emulator
def test_a_flydsl_version_is_found_after_the_cache_moves_and_where_it_cannot_be_written(
    operator, aot_dir, flydsl_cache, flydsl_compiles, monkeypatch, tmp_path
):
    run = build(flydsl_ahead(operator, aot_dir, [4, 8]))
    run(*cpu_call(4))
    (tmp_path / "file").touch()
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "file" / "cache"))
    a, b = cpu_call(8)
    assert torch.equal(run(a, b), a + b)
    assert not flydsl_compiles


@needs_flydsl
@needs_emulator
def test_a_flydsl_version_that_does_not_load_is_compiled_just_in_time(
    operator, aot_dir, flydsl_cache, flydsl_compiles, log
):
    kernel = flydsl_ahead(operator, aot_dir, [4])
    (version,) = aot_dir.rglob("*.pkl")
    version.write_bytes(version.read_bytes()[:100])
    a, b = cpu_call(4)
    assert torch.equal(build(kernel)(a, b), a + b)
    assert flydsl_compiles == ["add"]
    assert f"{version} is compiled ahead, but does not load: " in log.text

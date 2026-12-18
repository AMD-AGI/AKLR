# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import importlib.util
import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aklr.core import aot
from aklr.core.aot import CompileOutcome, CompileTask
from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import HipBuilder
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher
from aklr.core.validation.validators.bench import CompileRequest
from tests.op_case import GEMM_KERNEL_SOURCE, HIP_GEMM_KERNEL_SOURCE, OpCase

AiterBackend = aot.AOTBackend.resolve("aiter")
FlyDSLBackend = aot.AOTBackend.resolve("flydsl")
HipBackend = aot.AOTBackend.resolve("hip")
TritonBackend = aot.AOTBackend.resolve("triton")

MI355X = DeviceTarget.from_names("gfx950", "MI355X")
REPOSITORY = Path(__file__).resolve().parents[3]
AOT = REPOSITORY / "aklr/core/aot"


def test_importing_and_constructing_a_compiler_loads_no_torch_triton_aiter_or_validation():
    code = (
        "import sys\n"
        "from aklr.core import aot\n"
        "AiterBackend = aot.AOTBackend.resolve('aiter')\n"
        "from aklr.core.platform.device import DeviceTarget\n"
        "AiterBackend(DeviceTarget.from_names('gfx950', 'MI355X'))\n"
        "print(sorted(m for m in ('torch', 'triton', 'aiter', 'aklr.core.validation') if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_registered_backends_are_independent_of_validation_and_dispatch():
    assert set(aot.AOTBackend.names()) == {"triton", "flydsl", "hip", "aiter"}
    assert "backends" not in vars(aot)
    assert importlib.util.find_spec("aklr.core.aot.backends") is None
    assert "Compiler" not in vars(aot)
    assert not (AOT / "compiler.py").exists()
    scheduler = (AOT / "async_compile.py").read_text()
    assert "AiterBackend" not in scheduler and '"flydsl"' not in scheduler
    text = "\n".join(path.read_text() for path in AOT.rglob("*.py"))
    for word in (
        "mega_moe",
        "max_tokens_per_rank",
        "swiglu_limit",
        "single_rank_aiter_modules",
        "warmed_keys",
        "aklr.core.validation",
        "aklr.core.utils import testing",
        "flush_l2_cache",
        "static extraction",
        '"candidate"',
        '"baseline"',
        '"helper"',
        "data_ptr",
        "_cdata",
        "mock",
        "HIPDriver",
        "_get_package_name_and_build_path",
        "addaudithook",
        "CompileReport",
        "AKLR_KERNEL_CACHE_DIR",
    ):
        assert word not in text, word


@pytest.mark.parametrize(
    "target",
    [DeviceTarget.from_names(None, "MI300X"), DeviceTarget.from_names("gfx950", None), DeviceTarget()],
    ids=["no arch", "no hardware", "unknown"],
)
def test_a_compiler_is_only_for_a_target_it_supports(target):
    with pytest.raises(ValueError, match="complete"):
        aot.compile([], target=target)


def test_a_hip_kernel_compiled_ahead_is_the_library_its_first_call_on_the_gpu_loads(
    monkeypatch, hip_compiler
):
    source = HIP_GEMM_KERNEL_SOURCE.replace("gemm", "gemm_aot_reuse")
    schema = OpCase.of("gemm@1.0").schema(source, language="hip")
    compiler = HipBackend(MI355X)
    result = compiler.compile(schema)
    assert (result.backend, result.status, result.written, result.reused) == ("hip", "compiled", 1, 0)
    again = compiler.compile(schema)
    assert (again.backend, again.status, again.written, again.reused) == ("hip", "cached", 0, 1)

    monkeypatch.setattr(DeviceTarget, "current", classmethod(lambda cls, device=None: MI355X))
    runnable = HipBuilder().build(schema)
    assert Path(runnable.metadata.misc["library"]).name == f"{compiler.package(schema)}.so"
    assert hip_compiler == [compiler.package(schema)]


def test_a_kernel_in_another_language_has_no_hip_package_to_compile(hip_compiler):
    schema = OpCase.of("gemm@1.0").schema()
    compiler = HipBackend(MI355X)
    assert compiler.package(schema) is None
    with pytest.raises(ValueError, match=r"not a hip kernel"):
        compiler.compile(schema)
    assert hip_compiler == []


def test_a_hip_kernel_compiles_ahead_only_if_its_targets_match_the_compilers(hip_compiler):
    source = HIP_GEMM_KERNEL_SOURCE.replace("gemm", "gemm_aot_target")
    schema = OpCase.of("gemm@1.0").schema(source, language="hip")
    other = DeviceTarget.from_names("gfx942", "MI300X")
    schema = schema.model_copy(update={"kernel": schema.kernel.model_copy(update={"targets": (other,)})})
    with pytest.raises(ValueError, match=r"gfx942/MI300X.*not gfx950/MI355X"):
        HipBackend(MI355X).compile(schema)
    assert hip_compiler == []


@pytest.fixture
def zero_source():
    """A toy Triton kernel zeroing ``n`` floats of ``out``: its ASTSource at ``block``, with ``out`` and ``n``
    specialized as divisible by 16 if ``divisible``."""
    triton = pytest.importorskip("triton")
    from triton.compiler import ASTSource

    @triton.jit
    def zero(out, n, BLOCK: triton.language.constexpr):
        offsets = triton.language.arange(0, BLOCK)
        triton.language.store(out + offsets, 0.0, mask=offsets < n)

    def source(block=32, divisible=True):
        attrs = {(0,): [["tt.divisibility", 16]], (1,): [["tt.divisibility", 16]]} if divisible else {}
        signature = {"out": "*fp32", "n": "i32", "BLOCK": "constexpr"}
        return ASTSource(zero, signature=signature, constexprs={"BLOCK": block}, attrs=attrs)

    return source


def test_a_triton_kernel_compiled_ahead_is_tritons_own_compile_of_it_for_the_target(
    zero_source, monkeypatch, tmp_path
):
    import triton
    from triton.backends.compiler import GPUTarget

    options = {"num_warps": 8, "num_stages": 1}
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "direct"))
    direct = triton.compile(zero_source(), target=GPUTarget("hip", "gfx950", 64), options=options)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "ahead"))
    kernel, cached = TritonBackend(MI355X).compile(zero_source(), options=options)
    assert not cached
    assert kernel.hash == direct.hash

    same_arch, hit = TritonBackend(MI355X).compile(zero_source(), options={**options, "arch": "gfx950"})
    assert hit and same_arch.hash == direct.hash
    assert kernel.asm["hsaco"] == direct.asm["hsaco"]
    assert kernel.asm["hsaco"].startswith(b"\x7fELF")
    assert kernel.metadata.target == GPUTarget("hip", "gfx950", 64)
    assert (kernel.metadata.name, kernel.metadata.num_warps, kernel.metadata.num_stages) == ("zero", 8, 1)
    files = [Path(path) for path in kernel.metadata_group.values()]
    assert all(file.is_file() and file.is_relative_to(tmp_path / "ahead") for file in files)
    assert {"zero.json", "zero.hsaco"} <= set(kernel.metadata_group)
    assert kernel.module is None


@pytest.mark.parametrize(
    ("options", "override"),
    [({"arch": "gfx942"}, None), (None, "gfx942")],
    ids=["arch option", "override arch"],
)
def test_a_triton_kernel_compiles_ahead_for_no_arch_but_the_targets(
    zero_source, monkeypatch, tmp_path, options, override
):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    if override:
        monkeypatch.setenv("TRITON_OVERRIDE_ARCH", override)
    with pytest.raises(ValueError, match=r"gfx942.*only for gfx950"):
        TritonBackend(MI355X).compile(zero_source(), options=options)
    assert not any(tmp_path.iterdir())


def test_a_triton_kernel_compiles_ahead_once_for_each_constexpr_specialization_and_options(
    zero_source, monkeypatch, tmp_path
):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    compiler = TritonBackend(MI355X)
    base, _ = compiler.compile(zero_source(), options={"num_warps": 4})
    block, _ = compiler.compile(zero_source(block=64), options={"num_warps": 4})
    undivisible, _ = compiler.compile(zero_source(divisible=False), options={"num_warps": 4})
    warps, _ = compiler.compile(zero_source(), options={"num_warps": 8})

    assert len({kernel.hash for kernel in (base, block, undivisible, warps)}) == 4
    assert "end = 32 : i32" in base.asm["ttir"]
    assert "end = 64 : i32" in block.asm["ttir"]
    assert "tt.divisibility = 16" in base.asm["ttir"]
    assert "tt.divisibility = 16" not in undivisible.asm["ttir"]
    assert (base.metadata.num_warps, warps.metadata.num_warps) == (4, 8)


@pytest.fixture
def add_kernel(monkeypatch, tmp_path):
    """A toy Triton kernel adding two strided vectors, Triton's cache a temporary directory, and every compile
    Triton's listener reports: its hash and whether it hit the cache."""
    triton = pytest.importorskip("triton")
    tl = triton.language

    @triton.jit
    def add(x, y, out, n, stride_x, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        total = tl.load(x + offsets * stride_x, mask=mask) + tl.load(y + offsets, mask=mask)
        tl.store(out + offsets, total, mask=mask)

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    compiles = []

    def listener(*, src, metadata, metadata_group, times, cache_hit):
        compiles.append((metadata["hash"], cache_hit))

    monkeypatch.setattr(triton.knobs.compilation, "listener", listener)
    return SimpleNamespace(fn=add, compiles=compiles, cache=tmp_path / "triton")


def compile_add(compiler, kernel, *, dtype=torch.float32, n=1024, stride=1, block=256, num_warps=4, addr_x=0):
    """Compiles ``kernel`` through Triton's official binder + ASTSource + triton.compile with zero GPU driver."""
    from triton.runtime.jit import MockTensor

    class TensorSpec(MockTensor):
        def __init__(self, dt, shape, addr=0):
            super().__init__(dt, shape)
            self._addr = addr

        def data_ptr(self):
            return self._addr

    x = TensorSpec(dtype, [n], addr_x)
    y = TensorSpec(dtype, [n], 0)
    out = TensorSpec(dtype, [n], 0)
    source, options = compiler.source(kernel, x, y, out, n, stride, BLOCK=block, num_warps=num_warps)
    return compiler.compile(source, options=options)


def ast_source(kernel, *, dtype="fp32", n=1024, block=256, aligned=(0, 1, 2)):
    """The ASTSource a launch of ``kernel`` at ``n``, stride 1 and ``block`` specializes to on the GPU: each
    pointer within 2 GiB (AMD's buffer ops), those of ``aligned`` and ``n`` divisible by 16, stride 1 a
    constant."""
    from triton.compiler import ASTSource

    pointers = {"x": f"*{dtype}", "y": f"*{dtype}", "out": f"*{dtype}"}
    signature = pointers | {"n": "i32", "stride_x": "constexpr", "BLOCK": "constexpr"}
    divisible = [["tt.divisibility", 16]]
    within_2gb = [["tt.pointer_range", 32]]
    attrs = {(index,): divisible * (index in aligned) + within_2gb for index in range(len(pointers))}
    attrs |= {(3,): divisible * (n % 16 == 0), (4,): [], (5,): []}
    return ASTSource(kernel, signature=signature, constexprs={"stride_x": 1, "BLOCK": block}, attrs=attrs)


def test_a_launch_compiled_on_the_cpu_specializes_as_tritons_jit_on_the_gpu_and_files_its_group(add_kernel):
    compiler = TritonBackend(MI355X)
    launched, first_hit = compile_add(compiler, add_kernel.fn)
    explicit, second_hit = compiler.compile(ast_source(add_kernel.fn), options={"num_warps": 4})
    assert (first_hit, second_hit) == (False, True)
    assert launched.hash == explicit.hash
    assert (launched.metadata.target.arch, launched.metadata.target.warp_size) == ("gfx950", 64)
    assert {"add.hsaco", "add.json"} <= set(launched.metadata_group)
    assert all(Path(path).is_file() for path in launched.metadata_group.values())
    assert Path(launched.metadata_group["add.hsaco"]).read_bytes().startswith(b"\x7fELF")
    assert list(add_kernel.cache.rglob("__grp__add.json"))
    assert add_kernel.compiles == [(launched.hash, False), (launched.hash, True)]


def test_a_launch_compiled_again_in_a_new_jit_function_hits_the_cache_at_once(add_kernel):
    import triton

    compiler = TritonBackend(MI355X)
    first, hit1 = compile_add(compiler, add_kernel.fn)
    _, hit2 = compile_add(compiler, triton.jit(add_kernel.fn.fn))
    started = time.perf_counter()
    reloaded, hit3 = compile_add(compiler, triton.jit(add_kernel.fn.fn))
    elapsed = time.perf_counter() - started
    assert (hit1, hit2, hit3) == (False, True, True)
    assert reloaded.hash == first.hash
    assert add_kernel.compiles == [(first.hash, False), (first.hash, True), (first.hash, True)]
    assert elapsed < 0.05, elapsed


@pytest.mark.parametrize(
    ("change", "explicit"),
    [
        ({"n": 1000}, {"n": 1000}),
        ({"dtype": torch.float16}, {"dtype": "fp16"}),
        ({"block": 128}, {"block": 128}),
        ({"addr_x": 4}, {"aligned": (1, 2)}),
        ({"stride": 2}, None),
        ({"num_warps": 8}, None),
    ],
    ids=["shape", "dtype", "constexpr", "unaligned pointer", "stride other than 1", "num_warps"],
)
def test_each_axis_of_a_launch_compiles_its_own_specialization(add_kernel, change, explicit):
    compiler = TritonBackend(MI355X)
    base, base_hit = compile_add(compiler, add_kernel.fn)
    changed, changed_hit = compile_add(compiler, add_kernel.fn, **change)
    assert (base_hit, changed_hit) == (False, False)
    assert changed.hash != base.hash
    if explicit is not None:
        exp, exp_hit = compiler.compile(ast_source(add_kernel.fn, **explicit))
        assert exp_hit and changed.hash == exp.hash
    assert [hit for _, hit in add_kernel.compiles] == [False, False] + [True] * (explicit is not None)


def test_same_shape_different_specializations_all_compile_distinct_triton_artifacts(add_kernel):
    """Same shape (n=1024) under different dtype, stride, alignment, constexpr and num_warps produces 6
    distinct HSACOs matching Triton's native specialization."""
    compiler = TritonBackend(MI355X)
    variants = [
        {},
        {"dtype": torch.bfloat16},
        {"stride": 2},
        {"addr_x": 4},
        {"block": 128},
        {"num_warps": 8},
    ]
    hashes = [compile_add(compiler, add_kernel.fn, **variant)[0].hash for variant in variants]
    assert len(set(hashes)) == len(variants)
    assert len(list(add_kernel.cache.rglob("add.hsaco"))) == len(variants)


def test_a_launch_compiled_ahead_says_whether_tritons_cache_held_it(add_kernel):
    from triton.runtime.jit import MockTensor

    compiler = TritonBackend(MI355X)
    vectors = [MockTensor(torch.float32, [1024]) for _ in range(3)]
    first = compiler.compile_launch(add_kernel.fn, *vectors, 1024, 1, BLOCK=256, num_warps=4)
    again = compiler.compile_launch(add_kernel.fn, *vectors, 1024, 1, BLOCK=256, num_warps=4)
    assert (first.backend, first.status, first.written, first.reused) == ("triton", "compiled", 1, 0)
    assert (again.status, again.written, again.reused) == ("cached", 0, 1)
    assert [hit for _, hit in add_kernel.compiles] == [False, True]


def test_gluon_uses_its_native_frontend_and_actual_storage_range(monkeypatch, tmp_path):
    gluon = pytest.importorskip("triton.experimental.gluon")
    from triton.backends.compiler import Language
    from triton.experimental.gluon import language as gl

    @gluon.jit(debug=True)
    def fill(ptr):
        gl.store(ptr, 1.0)

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    compiler = TritonBackend(MI355X)
    large = torch.empty(2**29, dtype=torch.float32)
    source, options = compiler.source(fill, large[:1])
    assert source.language == Language.GLUON
    assert options["debug"] and ["tt.pointer_range", 32] not in source.attrs[(0,)]
    kernel, hit = compiler.compile(source, options=options)
    assert not hit and kernel.asm["hsaco"].startswith(b"\x7fELF")
    assert not kernel.module


def wrote_an_artifact(compiler):
    """A task returning a native compiled result after writing a real file."""
    entry = Path(os.environ["TRITON_CACHE_DIR"], "KEY")
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "k.hsaco").write_bytes(b"\x7fELF")
    return CompileOutcome("wrote", "triton", "compiled", written=1, calls=1)


def read_an_artifact(compiler):
    """A task reporting a native cache hit."""
    Path(os.environ["TRITON_CACHE_DIR"], "KEY", "k.hsaco").read_bytes()
    return CompileOutcome("read", "triton", "cached", reused=1, calls=1)


def compiled_nothing(compiler):
    """A task returning fallback when no compiled artifact was produced."""
    Path(os.environ["OUTSIDE_THE_CACHES"]).write_text("not a compiled kernel")
    return CompileOutcome("nothing", "flydsl", "fallback", reason="no compiled artifact", calls=2)


def left_to_the_gpu(compiler):
    why = "the Candidate did not build on the CPU: needs the GPU runtime"
    return CompileOutcome("left", "flydsl", "fallback", reason=why, fallbacks=(why,))


def broke(compiler):
    raise RuntimeError("the replay broke")


def appended(compiler, name):
    with open(os.environ["ORDER_FILE"], "a") as order:
        order.write(name + "\n")
    return CompileOutcome(name, "flydsl", "compiled", written=1, calls=1)


@pytest.fixture
def batch(monkeypatch, tmp_path):
    """compile_batch with Triton's cache a temporary directory and this checkout importable by its workers."""
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY), prepend=os.pathsep)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("OUTSIDE_THE_CACHES", str(tmp_path / "outside.txt"))
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    monkeypatch.setenv("AITER_JIT_DIR", str(tmp_path / "aiter-jit"))

    def run(tasks, **options):
        results = aot.compile(tasks, target=MI355X, scratch=tmp_path / "scratch", **options)
        return {result.key: result for result in results}, results

    return run


def test_a_replay_is_compiled_only_by_the_artifacts_it_filed_and_cached_by_those_it_reused(batch, tmp_path):
    outcomes, _ = batch([CompileTask("wrote", "triton", wrote_an_artifact, covers=("a.json",))], workers=1)
    wrote = outcomes["wrote"]
    assert (wrote.status, wrote.written, wrote.reused, wrote.covers) == ("compiled", 1, 0, ("a.json",))
    outcomes, _ = batch([CompileTask("read", "triton", read_an_artifact)], workers=1)
    assert (outcomes["read"].status, outcomes["read"].written, outcomes["read"].reused) == ("cached", 0, 1)
    outcomes, _ = batch([CompileTask("nothing", "flydsl", compiled_nothing)], workers=1)
    nothing = outcomes["nothing"]
    assert (nothing.status, nothing.written, nothing.reused, nothing.calls) == ("fallback", 0, 0, 2)
    assert "no compiled artifact" in nothing.reason
    assert (tmp_path / "outside.txt").is_file()


def test_a_replay_that_leaves_its_calls_to_the_gpu_says_why_and_one_that_breaks_fails(batch):
    outcomes, _ = batch(
        [CompileTask("left", "flydsl", left_to_the_gpu), CompileTask("broke", "flydsl", broke)], workers=2
    )
    assert outcomes["left"].status == "fallback"
    assert outcomes["left"].fallbacks == ("the Candidate did not build on the CPU: needs the GPU runtime",)
    assert "needs the GPU runtime" in outcomes["left"].reason
    assert outcomes["broke"].status == "failed" and "the replay broke" in outcomes["broke"].reason


def test_a_batch_runs_its_heaviest_tasks_first_each_key_once(batch, monkeypatch, tmp_path):
    order = tmp_path / "order"
    monkeypatch.setenv("ORDER_FILE", str(order))
    tasks = [
        CompileTask("light", "flydsl", partial(appended, name="light"), cost=1),
        CompileTask("heavy", "flydsl", partial(appended, name="heavy"), cost=float("inf")),
        CompileTask("middle", "flydsl", partial(appended, name="middle"), cost=5),
        CompileTask("middle", "flydsl", partial(appended, name="again"), cost=5),
    ]
    outcomes, _ = batch(tasks, workers=1)
    assert order.read_text().split() == ["heavy", "middle", "light"]
    assert {"heavy", "light", "middle"} <= set(outcomes) and "again" not in order.read_text()


def test_a_batch_past_its_budget_starts_nothing_and_says_so(batch, tmp_path):
    outcomes, _ = batch([CompileTask("late", "triton", wrote_an_artifact)], workers=1, budget_secs=0)
    assert outcomes["late"].status == "not_started"
    assert not (tmp_path / "triton" / "KEY").exists()


def no_calls():
    """The calls of a request no worker may make."""
    raise AssertionError("a request the CPU cannot compile ahead started a worker")


def schema_in(language, source=GEMM_KERNEL_SOURCE):
    return OpCase.of("gemm@1.0").schema(source, language=language)


def test_a_request_aot_cannot_compile_ahead_on_the_cpu_says_why_and_starts_no_worker(batch):
    requests = [
        CompileRequest("ranks", "candidate", no_calls, schema=schema_in("flydsl"), ranks=8, covers=("r",)),
        CompileRequest("library ranks", "baseline", no_calls, ranks=2),
        CompileRequest("triton", "candidate", no_calls, schema=schema_in("triton")),
        CompileRequest("hsaco", "incumbent", no_calls, schema=schema_in("hsaco")),
    ]
    outcomes, results = batch(requests, workers=1)
    assert len(results) == 4
    assert [(o.backend, o.role, o.status, o.covers) for o in results] == [
        ("flydsl", "candidate", "fallback", ("r",)),
        ("unknown", "baseline", "fallback", ("library ranks",)),
        ("triton", "candidate", "fallback", ("triton",)),
        ("hsaco", "incumbent", "cached", ("hsaco",)),
    ]
    assert "8 ranks" in outcomes["ranks"].reason and "first call on the GPU" in outcomes["ranks"].reason
    assert "2 ranks" in outcomes["library ranks"].reason
    assert "static extraction" in outcomes["triton"].reason
    assert "first call on the GPU" in outcomes["triton"].reason
    assert outcomes["hsaco"].reason == "embedded HSACO"


def test_requests_calling_one_hip_library_compile_it_once_for_all_of_them(batch):
    source = HIP_GEMM_KERNEL_SOURCE.replace("gemm", "gemm_aot_shared")
    requests = [
        CompileRequest(name, "candidate", no_calls, schema=schema_in("hip", source), covers=(name,))
        for name in ("one.json", "two.json")
    ]
    _, results = batch(requests, workers=1, budget_secs=0)
    (result,) = results
    assert (result.backend, result.status) == ("hip", "not_started")
    assert result.key == HipBackend.package(requests[0].schema)
    assert result.covers == ("one.json", "two.json")


def flydsl_calls():
    """The calls of a request: two FlyDSL launches, then one whose launcher fails."""
    calls = importlib.import_module("tests.core.aot.compile_only_calls")
    yield "first", partial(calls.first, 8)
    yield "second", partial(calls.second, 8)
    yield "broken", lambda: calls.flyc.compile(calls.first, 8)(8)


def library_calls():
    """The calls of a Baseline in a library: one FlyDSL launch."""
    calls = importlib.import_module("tests.core.aot.compile_only_calls")
    yield "first", partial(calls.first, 8)


def no_launch():
    yield "nothing", lambda: None


def repeated_launches():
    calls = importlib.import_module("tests.core.aot.compile_only_calls")
    for n in (8, 16, 32):
        yield str(n), partial(calls.first, n)


def unguarded_calls():
    from aiter.jit.utils.torch_guard import NONE_WRAPPED_OP, torch_compile_guard

    def native_query():
        raise AssertionError("called the native implementation")

    native_query.__module__ = "aiter.ops.example"
    NONE_WRAPPED_OP.append(native_query.__name__)
    try:
        yield "unwrapped", torch_compile_guard()(native_query)
    finally:
        NONE_WRAPPED_OP.remove(native_query.__name__)


@pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("aiter", "flydsl", "triton")),
    reason="needs aiter's FlyDSL dry run, flydsl and triton",
)
def test_calls_replay_in_aiters_dry_run_and_report_what_they_left_to_the_gpu(batch, tmp_path, monkeypatch):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    monkeypatch.setenv("CU_NUM", "256")
    requests = [
        CompileRequest("kernel", "candidate", flydsl_calls, schema=schema_in("flydsl"), covers=("k",)),
        CompileRequest("library", "baseline", library_calls, covers=("k",)),
        CompileRequest("idle", "incumbent", no_launch, schema=schema_in("flydsl")),
    ]
    _, results = batch(requests, workers=2)
    assert sorted(o.key for o in results) == ["aiter core", "idle", "kernel", "library"]
    by_key = {o.key: o for o in results}
    kernel = by_key["kernel"]
    assert (kernel.status, kernel.reused, kernel.calls, kernel.covers) == ("fallback", 0, 2, ("k",)), kernel
    assert len(kernel.fallbacks) == 1 and kernel.fallbacks[0].startswith("broken: ")
    library = by_key["library"]
    assert (library.backend, library.role, library.status, library.reused) == (
        "flydsl",
        "baseline",
        "verified",
        1,
    )
    assert library.fallbacks == ()
    idle = by_key["idle"]
    assert (idle.status, idle.reused) == ("fallback", 0)
    assert idle.reason.startswith("the calls requested no FlyDSL kernel in AITER's dry run")
    assert "may be compiled at its first call on the GPU" in idle.reason
    assert len(list((tmp_path / "flydsl").rglob("*.pkl"))) == 2


def test_compiling_ahead_leaves_dispatch_unwarmed_until_its_first_eager_call(
    batch, builder_registry, monkeypatch
):
    case = OpCase.of("gemm@1.0")
    schema = case.schema(GEMM_KERNEL_SOURCE, language="triton")
    contract = ContractRegistry.default().get(schema.contract_id)
    table = DispatchTable.from_schemas(
        contract,
        torch.device("cpu"),
        [(schema, builder_registry.build(schema), schema.workloads)],
        min_speedup=0,
    )
    dispatcher = KernelDispatcher(contract)
    dispatcher.set_table(table)
    batch([CompileTask("wrote", "triton", wrote_an_artifact)], workers=1)
    assert not table.warmed_keys

    call = case.call(case.inputs())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    assert dispatcher.dispatch(dict(call)) is FallbackReason.NOT_WARMED
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    dispatcher.dispatch(dict(call))
    assert len(table.warmed_keys) == 1


def noted_threads(compiler):
    """A task noting the CPU threads its process was given."""
    Path(os.environ["THREADS_FILE"]).write_text(os.environ["OMP_NUM_THREADS"])
    return CompileOutcome("light", "hip", "compiled", written=1)


def timed_build(compiler, note):
    """A heavy build noting when it ran and the build jobs it was given."""
    started = time.time()
    time.sleep(1.5)
    record = {"started": started, "ended": time.time(), "jobs": os.environ["AITER_MAX_JOBS"]}
    Path(note).write_text(json.dumps(record))
    return CompileOutcome(note, "hip", "compiled", written=1)


def most_at_once(spans):
    """The most of ``spans`` (start, end) running at one moment."""
    return max(sum(start <= moment < end for start, end in spans) for moment, _ in spans)


def test_heavy_builds_share_the_cpus_two_at_a_time_and_a_light_task_gets_its_share(
    batch, monkeypatch, tmp_path
):
    for name in ("OMP_NUM_THREADS", "AITER_MAX_JOBS", "MAX_JOBS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("THREADS_FILE", str(tmp_path / "threads"))
    builds = [
        CompileTask(
            f"build {index}", "hip", partial(timed_build, note=str(tmp_path / f"{index}")), heavy=True
        )
        for index in range(4)
    ]
    batch([*builds, CompileTask("light", "hip", noted_threads)], workers=14, jobs_per_worker=8)
    notes = [json.loads((tmp_path / f"{index}").read_text()) for index in range(4)]
    assert {note["jobs"] for note in notes} == {"56"}
    assert most_at_once([(note["started"], note["ended"]) for note in notes]) == 2
    assert (tmp_path / "threads").read_text() == "8"


def test_a_request_for_a_schema_without_a_kernel_or_in_another_language_starts_no_replay(batch):
    schema = OpCase.of("gemm@1.0").schema()
    custom = schema.model_copy(update={"kernel": schema.kernel.model_copy(update={"language": "custom"})})
    requests = [
        CompileRequest(
            "kernel-less", "candidate", no_calls, schema=schema.model_copy(update={"kernel": None})
        ),
        CompileRequest("custom", "candidate", no_calls, schema=custom),
    ]
    outcomes, results = batch(requests, workers=1)
    assert len(results) == 2
    assert (outcomes["kernel-less"].status, outcomes["kernel-less"].reason) == (
        "skipped",
        "the schema has no kernel",
    )
    assert (outcomes["custom"].backend, outcomes["custom"].status) == ("custom", "fallback")


needs_the_dry_run = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("aiter", "flydsl", "triton")),
    reason="needs aiter's FlyDSL dry run, flydsl and triton",
)


@needs_the_dry_run
def test_discovery_reports_unsupported_native_dependencies_before_invoking_them(batch, monkeypatch):
    monkeypatch.setenv("CU_NUM", "256")
    outcomes, _ = batch([CompileRequest("external", "baseline", unguarded_calls)], workers=1)
    assert outcomes["external"].status == "fallback"
    assert "no fake dispatch for aiter.ops.example.native_query" in outcomes["external"].reason
    assert not outcomes["external"].reused


def foreign_jit_calls():
    import tilelang

    @tilelang.jit
    def external(size):
        raise AssertionError("the FlyDSL scan invoked a different compiler")

    yield "foreign", partial(external, 16)


@needs_the_dry_run
@pytest.mark.skipif(importlib.util.find_spec("tilelang") is None, reason="needs TileLang")
def test_library_discovery_stops_at_a_foreign_jit(batch, monkeypatch):
    monkeypatch.setenv("CU_NUM", "256")
    outcomes, _ = batch([CompileRequest("external", "baseline", foreign_jit_calls)], workers=1)
    result = outcomes["external"]
    assert result.status == "fallback"
    assert "TileLang JIT" in result.reason
    assert result.reused == result.build_calls == 0


@needs_the_dry_run
def test_identification_scans_all_calls_but_builds_one_representative_per_native_key(
    batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    monkeypatch.setenv("CU_NUM", "256")
    requests = [
        CompileRequest(key, role, repeated_launches, schema=schema_in("flydsl"))
        for key, role in (("one", "candidate"), ("two", "incumbent"))
    ]
    outcomes, _ = batch(requests, workers=2)
    actual = [outcomes[key] for key in ("one", "two")]
    assert all(item.status == "verified" and item.reused == 1 for item in actual), actual
    assert sum(item.discovered for item in actual) == 6
    assert sum(item.build_calls for item in actual) == 1
    assert len(list((tmp_path / "flydsl").rglob("*.pkl"))) == 1


@needs_the_dry_run
def test_official_dry_run_compiles_flydsl_and_falls_back_cleanly_on_compile_only_none_and_triton(
    batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    monkeypatch.setenv("CU_NUM", "256")
    calls = importlib.import_module("tests.core.aot.compile_only_calls")
    results = aot.compile(
        [
            CompileTask("direct", "flydsl", calls.flydsl_direct_launch),
            CompileTask("staged", "flydsl", calls.flydsl_compile_then_call_fallback),
            CompileTask("triton_dry_run", "flydsl", calls.triton_in_flydsl_dry_run),
        ],
        target=MI355X,
        workers=1,
        scratch=tmp_path / "scratch",
    )
    by_key = {result.key: result for result in results}
    assert by_key["direct"].status == "verified" and by_key["direct"].reused == 2, by_key["direct"]
    stages = {path.parent.name for path in (tmp_path / "flydsl").rglob("*.pkl")}
    assert {name.split("_")[0] for name in stages} >= {"first", "second"}, stages
    assert by_key["staged"].fallbacks and "NoneType" in by_key["staged"].reason, by_key["staged"]
    assert by_key["triton_dry_run"].status == "fallback", by_key["triton_dry_run"]
    assert "outside the FlyDSL AOT dry run" in by_key["triton_dry_run"].reason


def test_native_abort_always_reports_worker_failure(batch, tmp_path):
    results = aot.compile(
        [
            CompileTask("no_gpu_abort", "flydsl", abort_no_rocm_device, role="baseline"),
            CompileTask("other_abort", "flydsl", abort_unexpected, role="baseline"),
        ],
        target=MI355X,
        workers=2,
        scratch=tmp_path / "scratch",
    )
    by_key = {result.key: result for result in results}
    assert by_key["no_gpu_abort"].status == "failed", by_key["no_gpu_abort"]
    assert "no ROCm-capable device is detected" in by_key["no_gpu_abort"].reason
    assert by_key["other_abort"].status == "failed", by_key["other_abort"]


def abort_no_rocm_device(_compiler):
    sys.stderr.write("fail to call hipGetDeviceCount ---> [HIP error](no ROCm-capable device is detected)\n")
    sys.stderr.flush()
    os.kill(os.getpid(), 6)


def abort_unexpected(_compiler):
    sys.stderr.write("unexpected native assertion failure\n")
    sys.stderr.flush()
    os.kill(os.getpid(), 6)


def test_no_file_or_request_alone_can_verify_a_replay(batch, tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "unrelated.pkl").write_bytes(b"unrelated")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(cache))
    outcomes, _ = batch([CompileTask("probe", "flydsl", missing_in_new_process)], workers=1)
    assert outcomes["probe"].status == "fallback"
    assert outcomes["probe"].reused == 0
    assert "missing specialization" in outcomes["probe"].reason


def missing_in_new_process(compiler):
    if os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") == "1":
        return CompileOutcome("probe", "flydsl", "fallback", reason="missing specialization")
    return CompileOutcome("probe", "flydsl", "requested", calls=1)


def test_a_successful_worker_without_native_requests_cannot_claim_verification(batch):
    outcomes, _ = batch([CompileTask("probe", "flydsl", no_native_launch)], workers=1)
    assert outcomes["probe"].status == "fallback"


def no_native_launch(compiler):
    return CompileOutcome("probe", "flydsl", "requested", calls=1)


def partly_requested(compiler):
    """A replay whose first calls requested two FlyDSL kernels and whose last call failed: under compile-only,
    its launcher got the None a compile-only ``flyc.compile`` returns."""
    compiler.extra["requests"] = ["kernel a", "kernel b"]
    failure = "m=8: 'NoneType' object is not callable"
    return CompileOutcome("partial", "flydsl", "requested", calls=2, reason=failure, fallbacks=(failure,))


def failed_before_the_check(compiler):
    """A replay whose call failed only before its run-only check."""
    compiler.extra["requests"] = ["kernel a", "kernel b"]
    if os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") == "1":
        return CompileOutcome("partial", "flydsl", "requested", calls=2)
    return partly_requested(compiler)


@pytest.mark.parametrize(
    ("replay", "reused"),
    [(partly_requested, 0), (failed_before_the_check, 2)],
    ids=["failed in its check too", "checked without a failure"],
)
def test_a_replay_with_a_failed_call_is_not_verified_and_counts_hits_only_its_check_proved(
    batch, replay, reused
):
    outcomes, _ = batch([CompileTask("partial", "flydsl", replay)], workers=1)
    partial_replay = outcomes["partial"]
    assert (partial_replay.status, partial_replay.reused, partial_replay.calls) == ("fallback", reused, 2)
    assert partial_replay.fallbacks == ("m=8: 'NoneType' object is not callable",)
    assert partial_replay.reason == "m=8: 'NoneType' object is not callable"


def missed_in_the_check(compiler):
    """A replay requesting one kernel whose run-only check requests the same key and then misses the cache."""
    compiler.extra["requests"] = ["kernel a"]
    if os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") == "1":
        miss = "first: no usable AOT cache for kernel a"
        return CompileOutcome("miss", "flydsl", "requested", calls=1, reason=miss, fallbacks=(miss,))
    return CompileOutcome("miss", "flydsl", "requested", calls=1)


def test_a_check_that_misses_the_cache_proves_no_hit_even_for_the_same_key(batch):
    outcomes, _ = batch([CompileTask("miss", "flydsl", missed_in_the_check)], workers=1)
    missed = outcomes["miss"]
    assert (missed.status, missed.reused, missed.calls) == ("fallback", 0, 1)
    assert missed.fallbacks == ("first: no usable AOT cache for kernel a",)
    assert missed.reason == "first: no usable AOT cache for kernel a"


def reason_in_the_check(compiler):
    """A replay requesting one kernel whose run-only check gives a reason but lists no failed call."""
    compiler.extra["requests"] = ["kernel a"]
    if os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") == "1":
        return CompileOutcome("reason", "flydsl", "requested", calls=1, reason="the check stopped early")
    return CompileOutcome("reason", "flydsl", "requested", calls=1)


def reason_before_the_check(compiler):
    """A replay requesting one kernel that gives a reason, but lists no failed call, before a clean check."""
    compiler.extra["requests"] = ["kernel a"]
    if os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") == "1":
        return CompileOutcome("reason", "flydsl", "requested", calls=1)
    return CompileOutcome("reason", "flydsl", "requested", calls=1, reason="the check stopped early")


@pytest.mark.parametrize(
    ("replay", "reused"),
    [(reason_in_the_check, 0), (reason_before_the_check, 1)],
    ids=["in its check", "before its check"],
)
def test_a_replay_giving_a_reason_alone_is_not_verified(batch, replay, reused):
    outcomes, _ = batch([CompileTask("reason", "flydsl", replay)], workers=1)
    explained = outcomes["reason"]
    assert (explained.status, explained.reused, explained.calls) == ("fallback", reused, 1)
    assert (explained.reason, explained.fallbacks) == ("the check stopped early", ())


def unconfirmed_after_a_failure(compiler):
    """A replay whose call failed and whose run-only check requested nothing."""
    if os.environ.get("FLYDSL_RUNTIME_RUN_ONLY") == "1":
        return CompileOutcome("partial", "flydsl", "requested", calls=2)
    return partly_requested(compiler)


def test_a_replay_its_check_cannot_confirm_keeps_the_failures_of_its_first_run(batch):
    outcomes, _ = batch([CompileTask("partial", "flydsl", unconfirmed_after_a_failure)], workers=1)
    partial_replay = outcomes["partial"]
    assert (partial_replay.status, partial_replay.reused) == ("fallback", 0)
    assert partial_replay.fallbacks == ("m=8: 'NoneType' object is not callable",)
    assert partial_replay.reason.startswith("FlyDSL replay coverage changed; m=8")


def test_a_hip_build_marker_without_the_library_cannot_count_as_a_build(monkeypatch, tmp_path):
    from aklr.core.jit import hip_extension

    def missing(*args):
        (tmp_path / "built").touch()
        return tmp_path / "missing.so"

    monkeypatch.setattr(hip_extension, "load_library", missing)
    schema = OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")
    with pytest.raises(RuntimeError, match="missing.so"):
        HipBackend(MI355X).compile(schema)


def test_same_key_on_two_backends_has_independent_futures(batch, tmp_path, monkeypatch):
    from aklr.core import aot

    (tmp_path / "aiter.py").write_text('raise AssertionError("unrelated import")')
    monkeypatch.syspath_prepend(str(tmp_path))
    order = tmp_path / "order"
    monkeypatch.setenv("ORDER_FILE", str(order))
    tasks = [
        CompileTask("shared", backend, partial(appended, name=backend))
        for backend in ("triton", "hip", "triton")
    ]
    results = aot.compile(tasks, target=MI355X, workers=1)
    assert len(results) == 2
    assert order.read_text().split() == ["triton", "hip"]


def record_worker(backend):
    return CompileOutcome("", backend.name, "compiled", reason=str(os.getpid()))


def unidentified(backend):
    return CompileOutcome("", backend.name, "fallback", reason="no native key")


def one_key(backend):
    backend.extra["specializations"] = [(0, ["k"])]
    return CompileOutcome("", backend.name, "requested", discovered=1)


def compile_without_check(backend, selection):
    return CompileOutcome("", backend.name, "compiled", written=len(selection))


def test_discovery_and_build_without_a_check_cannot_claim_reuse(batch):
    task = CompileTask("call", "triton", compile_without_check, identify=one_key, reusable=True)
    outcomes, _ = batch([task], workers=1)
    assert outcomes["call"].status == "compiled"
    assert outcomes["call"].reused == 0


def test_caller_labels_do_not_deduplicate_discovery(batch):
    tasks = [
        CompileTask("same", "triton", record_worker, covers=(name,), identify=unidentified)
        for name in ("one", "two")
    ]
    _, results = batch(tasks, workers=2)
    assert [item.covers for item in results] == [("one",), ("two",)]


def test_reusable_workers_are_isolated_after_native_failure_and_between_backends(batch):
    tasks = [
        CompileTask("one", "triton", record_worker, reusable=True),
        CompileTask("two", "triton", record_worker, reusable=True),
        CompileTask("crash", "triton", abort_unexpected, reusable=True),
        CompileTask("three", "triton", record_worker, reusable=True),
        CompileTask("other", "hip", record_worker, reusable=True),
    ]
    outcomes, _ = batch(tasks, workers=1)
    assert outcomes["one"].reason == outcomes["two"].reason
    assert outcomes["crash"].status == "failed" and "exit -6" in outcomes["crash"].reason
    assert len({outcomes[name].reason for name in ("one", "three", "other")}) == 3
    assert all(outcomes[name].status == "compiled" for name in ("one", "two", "three", "other"))


def unsupported_replay(backend):
    with open(os.environ["ORDER_FILE"], "a") as order:
        order.write(backend.name + "\n")
    return CompileOutcome("invalid", backend.name, "requested")


def test_only_the_requesting_backend_can_schedule_a_replay(batch, tmp_path, monkeypatch):
    order = tmp_path / "calls"
    monkeypatch.setenv("ORDER_FILE", str(order))
    outcomes, _ = batch([CompileTask("invalid", "hip", unsupported_replay)], workers=1)
    assert order.read_text().splitlines() == ["hip"]
    assert outcomes["invalid"].status == "failed"


def test_first_submission_owns_the_work_even_when_a_duplicate_costs_more(batch, tmp_path, monkeypatch):
    order = tmp_path / "order"
    monkeypatch.setenv("ORDER_FILE", str(order))
    batch(
        [
            CompileTask("same", "hip", partial(appended, name="first")),
            CompileTask("same", "hip", partial(appended, name="later"), cost=5),
        ],
        workers=1,
    )
    assert order.read_text().splitlines() == ["first"]


def test_importable_backend_registered_after_import_can_compile_and_restore(tmp_path, monkeypatch):
    (tmp_path / "extension.py").write_text(
        "from aklr.core.aot import AOTBackend\n"
        "class Extension(AOTBackend, name='example'):\n"
        "    caches = {'example': None}\n"
        "    packages = ('example-package',)\n"
    )
    (tmp_path / "calls.py").write_text(
        "from pathlib import Path\n"
        "from aklr.core.aot import CompileOutcome\n"
        "def build(backend):\n"
        "    Path('cache').mkdir()\n"
        "    Path('cache/file').write_bytes(b'example')\n"
        "    return CompileOutcome('k', backend.name, 'compiled')\n"
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(REPOSITORY), str(tmp_path))), prepend=os.pathsep)
    code = """
from pathlib import Path
from aklr.core import aot
from aklr.core.platform.device import DeviceTarget
import extension
from calls import build
target = DeviceTarget.from_names("gfx950", "MI355X")
result, = aot.compile([aot.CompileTask("k", "example", build)], target=target)
assert result.status == "compiled", result
aot.save(Path("artifact"), {"example": Path("cache")}, target)
manifest = aot.artifacts.read_manifest(Path("artifact"))
assert "example-package" in manifest["binding"]["packages"]
aot.load(Path("artifact"), {"example": Path("out")}, target)
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)
    assert (tmp_path / "out/file").read_bytes() == b"example"


def test_default_target_and_language_are_not_imposed_by_the_aot_api():
    target = DeviceTarget.from_names("gfx942", "MI300X")
    assert aot.compile([], target=target) == ()
    assert "runtime" not in aot.AOTBackend.names()


def test_triton_uses_the_native_wave_size_for_each_target():
    pytest.importorskip("triton")
    from triton.backends.amd.compiler import HIPOptions

    for arch, hardware in (("gfx950", "MI355X"), ("gfx1100", "RX7900XTX")):
        backend = TritonBackend(DeviceTarget.from_names(arch, hardware))
        assert backend.gpu_target().warp_size == HIPOptions(arch=arch).warp_size


def test_flydsl_replay_honors_the_configured_compute_units(batch, monkeypatch):
    if importlib.util.find_spec("aiter") is None:
        pytest.skip("needs aiter")
    monkeypatch.setenv("CU_NUM", "128")
    target = DeviceTarget.from_names("gfx950", "MI350P")
    task = CompileTask("device", "flydsl", inspect_replay_device)
    results = aot.compile([task], target=target, workers=1)
    assert results[-1].reason == "AMD Instinct MI350P 128", results


def inspect_replay_device(backend):
    with backend.compile_context():
        props = torch.cuda.get_device_properties(0)
        return CompileOutcome(
            "device", "flydsl", "skipped", reason=f"{props.name} {props.multi_processor_count}"
        )


def test_native_compile_limits_reach_isolated_workers(batch, monkeypatch):
    monkeypatch.setenv("MAX_JOBS", "2")
    monkeypatch.setenv("AITER_MAX_JOBS", "3")
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    outcomes, _ = batch(
        [CompileTask(name, name, native_settings) for name in ("hip", "aiter", "flydsl")],
        workers=2,
        jobs_per_worker=8,
    )
    for name in ("hip", "aiter", "flydsl"):
        assert outcomes[name].reason == "2 3 1", outcomes[name]


def native_settings(backend):
    settings = " ".join(os.environ[k] for k in ("MAX_JOBS", "AITER_MAX_JOBS", "OMP_NUM_THREADS"))
    return CompileOutcome(backend.name, backend.name, "skipped", reason=settings)


def test_compile_status_round_trips_and_rejects_unrecognized_values():
    from dataclasses import asdict

    item = aot.CompileOutcome("one", "hip", "cached")
    assert item.status is aot.CompileStatus.CACHED
    assert json.loads(json.dumps(asdict(item)))["status"] == "cached"
    with pytest.raises(ValueError):
        aot.CompileOutcome("one", "hip", "other")

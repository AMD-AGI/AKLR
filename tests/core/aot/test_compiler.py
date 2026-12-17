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

import aklr.core.aot.compiler as compiler_module
from aklr.core.aot.compiler import Compiler, CompileResult, CompileTask
from aklr.core.contract.baseline import OpBaseline
from aklr.core.contract.registry import ContractRegistry
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import HipBuilder
from aklr.core.runtime.dispatch import DispatchTable, FallbackReason, KernelDispatcher
from tests.op_case import GEMM_KERNEL_SOURCE, HIP_GEMM_KERNEL_SOURCE, OpCase

MI355X = DeviceTarget.from_names("gfx950", "MI355X")
REPOSITORY = Path(__file__).resolve().parents[3]
AOT = REPOSITORY / "aklr/core/aot"


def test_importing_and_constructing_a_compiler_loads_no_torch_triton_aiter_or_validation():
    code = (
        "import sys\n"
        "import aklr.core.aot\n"
        "import aklr.core.aot.compiler, aklr.core.aot.async_compile, aklr.core.aot.artifacts\n"
        "from aklr.core.aot import Compiler\n"
        "from aklr.core.platform.device import DeviceTarget\n"
        "Compiler(DeviceTarget.from_names('gfx950', 'MI355X'))\n"
        "print(sorted(m for m in ('torch', 'triton', 'aiter', 'aklr.core.validation') if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


def test_the_aot_package_is_three_modules_naming_no_op_and_warming_no_dispatch():
    assert sorted(path.name for path in AOT.glob("*.py")) == [
        "__init__.py",
        "artifacts.py",
        "async_compile.py",
        "compiler.py",
    ]
    text = "\n".join(path.read_text() for path in AOT.glob("*.py"))
    for word in (
        "mega_moe",
        "max_tokens_per_rank",
        "swiglu_limit",
        "single_rank_aiter_modules",
        "warmed_keys",
        "aklr.core.validation",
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
    [DeviceTarget.from_names("gfx942", "MI300X"), DeviceTarget.from_names("gfx950", None), DeviceTarget()],
    ids=["other gpu", "no hardware", "unknown"],
)
def test_a_compiler_is_only_for_a_target_it_supports(target):
    with pytest.raises(ValueError, match=r"only for gfx950/MI355X"):
        Compiler(target)


def test_a_hip_kernel_compiled_ahead_is_the_library_its_first_call_on_the_gpu_loads(
    monkeypatch, hip_compiler
):
    source = HIP_GEMM_KERNEL_SOURCE.replace("gemm", "gemm_aot_reuse")
    schema = OpCase.of("gemm@1.0").schema(source, language="hip")
    compiler = Compiler(MI355X)
    result = compiler.compile_hip(schema)
    assert (result.backend, result.status, result.written, result.reused) == ("hip", "compiled", 1, 0)
    again = compiler.compile_hip(schema)
    assert (again.backend, again.status, again.written, again.reused) == ("hip", "cached", 0, 1)

    monkeypatch.setattr(DeviceTarget, "current", classmethod(lambda cls, device=None: MI355X))
    runnable = HipBuilder().build(schema)
    assert Path(runnable.metadata.misc["library"]).name == f"{compiler.hip_package(schema)}.so"
    assert hip_compiler == [compiler.hip_package(schema)]


def test_a_kernel_in_another_language_has_no_hip_package_to_compile(hip_compiler):
    schema = OpCase.of("gemm@1.0").schema()
    compiler = Compiler(MI355X)
    assert compiler.hip_package(schema) is None
    with pytest.raises(ValueError, match=r"not a hip kernel"):
        compiler.compile_hip(schema)
    assert hip_compiler == []


def test_a_hip_kernel_compiles_ahead_only_if_its_targets_match_the_compilers(hip_compiler):
    source = HIP_GEMM_KERNEL_SOURCE.replace("gemm", "gemm_aot_target")
    schema = OpCase.of("gemm@1.0").schema(source, language="hip")
    other = DeviceTarget.from_names("gfx942", "MI300X")
    schema = schema.model_copy(update={"kernel": schema.kernel.model_copy(update={"targets": (other,)})})
    with pytest.raises(ValueError, match=r"gfx942/MI300X.*not gfx950/MI355X"):
        Compiler(MI355X).compile_hip(schema)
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
    kernel, cached = Compiler(MI355X).compile_triton(zero_source(), options=options)
    assert not cached
    assert kernel.hash == direct.hash

    same_arch, hit = Compiler(MI355X).compile_triton(zero_source(), options={**options, "arch": "gfx950"})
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
        Compiler(MI355X).compile_triton(zero_source(), options=options)
    assert not any(tmp_path.iterdir())


def test_a_triton_kernel_compiles_ahead_once_for_each_constexpr_specialization_and_options(
    zero_source, monkeypatch, tmp_path
):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    compiler = Compiler(MI355X)
    base, _ = compiler.compile_triton(zero_source(), options={"num_warps": 4})
    block, _ = compiler.compile_triton(zero_source(block=64), options={"num_warps": 4})
    undivisible, _ = compiler.compile_triton(zero_source(divisible=False), options={"num_warps": 4})
    warps, _ = compiler.compile_triton(zero_source(), options={"num_warps": 8})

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
    source, options = compiler.triton_source(kernel, x, y, out, n, stride, BLOCK=block, num_warps=num_warps)
    return compiler.compile_triton(source, options=options)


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
    compiler = Compiler(MI355X)
    launched, first_hit = compile_add(compiler, add_kernel.fn)
    explicit, second_hit = compiler.compile_triton(ast_source(add_kernel.fn), options={"num_warps": 4})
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

    compiler = Compiler(MI355X)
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
    compiler = Compiler(MI355X)
    base, base_hit = compile_add(compiler, add_kernel.fn)
    changed, changed_hit = compile_add(compiler, add_kernel.fn, **change)
    assert (base_hit, changed_hit) == (False, False)
    assert changed.hash != base.hash
    if explicit is not None:
        exp, exp_hit = compiler.compile_triton(ast_source(add_kernel.fn, **explicit))
        assert exp_hit and changed.hash == exp.hash
    assert [hit for _, hit in add_kernel.compiles] == [False, False] + [True] * (explicit is not None)


def test_same_shape_different_specializations_all_compile_distinct_triton_artifacts(add_kernel):
    """Same shape (n=1024) under different dtype, stride, alignment, constexpr and num_warps produces 6
    distinct HSACOs matching Triton's native specialization."""
    compiler = Compiler(MI355X)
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


class StandIn(OpBaseline):
    def baseline(self, **call):
        raise NotImplementedError


class TwoModules(StandIn):
    aiter_modules = ("module_a", "module_shared")


class ThreeModules(StandIn):
    aiter_modules = ("module_b", "module_shared", "module_c")


class OnOneRank(StandIn):
    def aot_modules(self, schema, ranks):
        return ("module_single",) if ranks == 1 else ()


def baselined(baseline):
    return SimpleNamespace(baseline=baseline)


def test_the_aiter_modules_of_several_baselines_build_each_once_each_baselines_heaviest_first():
    schemas = [
        baselined(TwoModules()),
        baselined(ThreeModules()),
        baselined(StandIn()),
        baselined(TwoModules()),
    ]
    modules = Compiler(MI355X).aiter_modules(schemas, ranks_of=lambda schema: 1)
    assert modules == ["module_a", "module_b", "module_shared", "module_c"]


def test_a_baseline_names_its_aiter_modules_for_the_ranks_it_runs_on():
    compiler = Compiler(MI355X)
    assert compiler.aiter_modules([baselined(OnOneRank())], ranks_of=lambda schema: 1) == ["module_single"]
    assert compiler.aiter_modules([baselined(OnOneRank())], ranks_of=lambda schema: 8) == []
    assert StandIn().aot_modules(None, 1) == () and StandIn().aot_commands(None, {}, 8) == ()


def mega_moe_on(ranks):
    """A toy MegaMoE schema on ``ranks``, at DeepSeek-V4-Pro's shape."""
    case = OpCase.of("mega_moe@1.0")
    axes = {"model_dim": 7168, "n_experts": 48, "topk": 6, "inter_dim": 3072}
    attrs = case.point.attrs | {"ep_size": ranks}
    return OpCase(case.point.model_copy(update={"attrs": attrs, "axes": case.point.axes | axes})).schema()


def test_the_mega_moe_baseline_builds_the_aiter_modules_of_its_fused_moe_fallback_only_on_one_rank():
    compiler = Compiler(MI355X)
    fused_moe = ["module_moe_asm", "module_quant", "module_moe_opus", "module_moe_fmoe_asm"]
    assert compiler.aiter_modules([OpCase.of("mega_moe@1.0").schema()]) == fused_moe
    assert compiler.aiter_modules([mega_moe_on(8)]) == []


def test_the_mega_moe_baseline_compiles_ahead_by_aiters_aot_at_its_point_capacity_and_quant(monkeypatch):
    schema = mega_moe_on(8)
    compiler = Compiler(MI355X)
    (command,) = compiler.aot_commands(schema, schema.workloads[0].axes, 8)
    assert command == (
        sys.executable,
        *("-m", "aiter.aot.flydsl.mega_moe", "--world-size", "8", "--experts-per-rank", "48", "--topk", "6"),
        *("--model-dim", "7168", "--inter-dim", "3072", "--swiglu-limit", "10.0", "--mtpr", "8192"),
        *("--quant", "a8w4"),
    )
    monkeypatch.setattr(type(schema.baseline), "max_tokens_per_rank", 4096)
    monkeypatch.setattr(type(schema.baseline), "quant", "a4w4")
    (command,) = compiler.aot_commands(schema, schema.workloads[0].axes, 8)
    assert command[-4:] == ("--mtpr", "4096", "--quant", "a4w4")


@pytest.mark.parametrize(
    ("schema", "ranks"),
    [(OpCase.of("gemm@1.0").schema(), 1), (mega_moe_on(1), 1), (mega_moe_on(2), 2)],
    ids=["another baseline", "one rank", "two ranks"],
)
def test_only_the_mega_moe_baseline_on_8_ranks_has_an_aot_command(schema, ranks):
    assert Compiler(MI355X).aot_commands(schema, schema.workloads[0].axes, ranks) == []


@pytest.fixture
def aiter_build(monkeypatch, tmp_path):
    """aiter's jit dir a temporary directory, and its module build writing only the library. The names built."""
    core = pytest.importorskip("aiter.jit.core")
    built = []

    def build_module(*, md_name, srcs, **_):
        assert srcs
        built.append(md_name)
        (tmp_path / f"{md_name}.so").touch()

    monkeypatch.setattr(core, "get_user_jit_dir", lambda: str(tmp_path))
    monkeypatch.setattr(core, "build_module", build_module)
    monkeypatch.setattr(
        core, "get_module", lambda name: SimpleNamespace(__file__=str(tmp_path / f"{name}.so"))
    )
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    return built


def test_an_aiter_module_builds_once_into_aiters_jit_dir(aiter_build, tmp_path):
    compiler = Compiler(MI355X)
    first = compiler.compile_aiter_module("module_moe_asm")
    again = compiler.compile_aiter_module("module_moe_asm")
    assert (first.backend, first.status, first.written, first.reused) == ("aiter", "compiled", 1, 0)
    assert (again.backend, again.status, again.written, again.reused) == ("aiter", "cached", 0, 1)
    assert (tmp_path / "module_moe_asm.so").is_file()
    assert aiter_build == ["module_moe_asm"]


@pytest.mark.parametrize("existing", [False, True])
def test_aiter_rejects_an_unloadable_library(aiter_build, tmp_path, monkeypatch, existing):
    from aiter.jit import core

    def reject(name):
        raise ImportError(f"invalid library {name}")

    if existing:
        (tmp_path / "module_moe_asm.so").write_bytes(b"broken")
    monkeypatch.setattr(core, "get_module", reject)
    with pytest.raises(ImportError, match="invalid library module_moe_asm"):
        Compiler(MI355X).compile_aiter_module("module_moe_asm")


def test_an_aiter_module_whose_build_leaves_no_library_fails(aiter_build, monkeypatch):
    from aiter.jit import core

    monkeypatch.setattr(core, "build_module", lambda **_: None)
    with pytest.raises(RuntimeError, match=r"aiter built module_moe_asm but no .*module_moe_asm.so"):
        Compiler(MI355X).compile_aiter_module("module_moe_asm")


@pytest.mark.parametrize(
    ("name", "gpu_archs", "match"),
    [
        (
            "module_not_in_aiter",
            "gfx950",
            r"aiter's optCompilerConfig.json has no module module_not_in_aiter",
        ),
        ("module_moe_asm", "gfx942", r"GPU_ARCHS is gfx942, not gfx950"),
        ("module_moe_asm", "gfx942;gfx950", r"GPU_ARCHS is gfx942;gfx950, not gfx950"),
    ],
    ids=["unknown module", "another arch", "more archs"],
)
def test_an_aiter_module_builds_only_if_aiter_knows_it_and_only_for_the_target(
    aiter_build, monkeypatch, name, gpu_archs, match
):
    monkeypatch.setenv("GPU_ARCHS", gpu_archs)
    with pytest.raises(ValueError, match=match):
        Compiler(MI355X).compile_aiter_module(name)
    assert aiter_build == []


def test_an_aiter_module_for_another_gpu_archs_is_refused_before_aiter_is_imported():
    code = (
        "import sys\n"
        "from aklr.core.aot import Compiler\n"
        "from aklr.core.platform.device import DeviceTarget\n"
        "try:\n"
        "    Compiler(DeviceTarget.from_names('gfx950', 'MI355X')).compile_aiter_module('module_moe_asm')\n"
        "except ValueError as error:\n"
        "    print(error, 'aiter' in sys.modules)\n"
    )
    env = {**os.environ, "GPU_ARCHS": "gfx942"}
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert result.stdout.strip() == "GPU_ARCHS is gfx942, not gfx950 False"


def wrote_an_artifact(compiler):
    """A task returning a native compiled result after writing a real file."""
    entry = Path(os.environ["TRITON_CACHE_DIR"], "KEY")
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "k.hsaco").write_bytes(b"\x7fELF")
    return CompileResult("wrote", "triton", "compiled", written=1, calls=1)


def read_an_artifact(compiler):
    """A task reporting a native cache hit."""
    Path(os.environ["TRITON_CACHE_DIR"], "KEY", "k.hsaco").read_bytes()
    return CompileResult("read", "triton", "cached", reused=1, calls=1)


def compiled_nothing(compiler):
    """A task returning fallback when no compiled artifact was produced."""
    Path(os.environ["OUTSIDE_THE_CACHES"]).write_text("not a compiled kernel")
    return CompileResult("nothing", "flydsl", "fallback", reason="no compiled artifact", calls=2)


def left_to_the_gpu(compiler):
    why = "the Candidate did not build on the CPU: needs the GPU runtime"
    return CompileResult("left", "flydsl", "fallback", reason=why, fallbacks=(why,))


def broke(compiler):
    raise RuntimeError("the replay broke")


def appended(compiler, name):
    with open(os.environ["ORDER_FILE"], "a") as order:
        order.write(name + "\n")
    return CompileResult(name, "flydsl", "compiled", written=1, calls=1)


@pytest.fixture
def batch(monkeypatch, tmp_path):
    """compile_batch with Triton's cache a temporary directory and this checkout importable by its workers."""
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("OUTSIDE_THE_CACHES", str(tmp_path / "outside.txt"))
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    monkeypatch.setenv("AITER_JIT_DIR", str(tmp_path / "aiter-jit"))

    def run(tasks, **options):
        results = Compiler(MI355X).compile_batch(tasks, scratch=tmp_path / "scratch", **options)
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
    """A replay noting the CPU threads its process was given."""
    Path(os.environ["THREADS_FILE"]).write_text(os.environ["OMP_NUM_THREADS"])
    return CompileResult("light", "flydsl", "compiled", written=1, calls=1)


# An ahead-of-time command noting when it ran and the build jobs it was given, then filing a FlyDSL kernel.
TIMED_COMMAND = """
import json, os, sys, time
from pathlib import Path
started = time.time()
time.sleep(1.5)
kernel = Path(os.environ["FLYDSL_RUNTIME_CACHE_DIR"], "k", "kernel.pkl")
if "--check" in sys.argv:
    sys.exit(0 if kernel.read_bytes() == b"kernel" else 1)
kernel.parent.mkdir(parents=True, exist_ok=True)
kernel.write_bytes(b"kernel")
note = {"started": started, "ended": time.time(), "jobs": os.environ["AITER_MAX_JOBS"]}
Path(sys.argv[1]).write_text(json.dumps(note))
"""


def most_at_once(spans):
    """The most of ``spans`` (start, end) running at one moment."""
    return max(sum(start <= moment < end for start, end in spans) for moment, _ in spans)


def test_heavy_builds_share_the_cpus_two_at_a_time_and_a_light_task_gets_its_share(
    batch, monkeypatch, tmp_path
):
    monkeypatch.setattr(compiler_module, "available_resources", lambda: (112, 14 * 16 * 2**30))
    monkeypatch.setenv("THREADS_FILE", str(tmp_path / "threads"))
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    commands = [
        CompileTask(
            f"command {index}",
            "flydsl",
            partial(
                Compiler.compile_command,
                argv=(sys.executable, "-c", TIMED_COMMAND, str(tmp_path / f"{index}")),
            ),
            heavy=True,
        )
        for index in range(4)
    ]
    Compiler(MI355X).compile_batch(
        [*commands, CompileTask("light", "flydsl", noted_threads)],
        scratch=tmp_path / "scratch",
    )
    notes = [json.loads((tmp_path / f"{index}").read_text()) for index in range(4)]
    assert {note["jobs"] for note in notes} == {"56"}
    assert most_at_once([(note["started"], note["ended"]) for note in notes]) == 2
    assert (tmp_path / "threads").read_text() == "8"


def test_a_command_must_pass_its_own_native_check(monkeypatch, tmp_path):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    command = (sys.executable, "-c", TIMED_COMMAND, str(tmp_path / "note"))
    monkeypatch.setenv("AITER_MAX_JOBS", "1")
    outcome = Compiler(MI355X).compile_command(command)
    assert outcome.status == "verified"
    broken = (sys.executable, "-c", "import sys; sys.exit(int('--check' in sys.argv))")
    with pytest.raises(subprocess.CalledProcessError):
        Compiler(MI355X).compile_command(broken)


needs_the_dry_run = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("aiter", "flydsl", "triton")),
    reason="needs aiter's FlyDSL dry run, flydsl and triton",
)


@needs_the_dry_run
def test_official_dry_run_compiles_flydsl_and_falls_back_cleanly_on_compile_only_none_and_triton(
    batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    calls = importlib.import_module("tests.core.aot.compile_only_calls")
    results = Compiler(MI355X).compile_batch(
        [
            CompileTask("direct", "flydsl", calls.flydsl_direct_launch),
            CompileTask("staged", "flydsl", calls.flydsl_compile_then_call_fallback),
            CompileTask("triton_dry_run", "triton", calls.triton_in_flydsl_dry_run),
        ],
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


@needs_the_dry_run
def test_runtime_helpers_defer_device_only_extensions_and_compile_flush(batch, tmp_path, monkeypatch):
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path / "tvm-ffi"))
    task = CompileTask("runtime helpers", "runtime", Compiler.compile_runtime_helpers, role="runtime")
    results = Compiler(MI355X).compile_batch([task], workers=1, scratch=tmp_path / "scratch")
    outcome = next(outcome for outcome in results if outcome.key == "runtime helpers")
    assert outcome.status == "compiled", outcome
    assert any("HIPUtils" in reason for reason in outcome.fallbacks)
    if importlib.util.find_spec("tvm_ffi") is not None:
        assert any("tvm_ffi" in reason for reason in outcome.fallbacks)
    assert not list((tmp_path / "triton").rglob("hip_utils*.so"))
    assert not list((tmp_path / "tvm-ffi").glob("*-rocm.so"))
    assert next(result for result in results if result.key == "aiter core").status == "verified"
    assert list((tmp_path / "triton").rglob("_flush_l2_cache_kernel.hsaco"))


def test_native_abort_always_reports_worker_failure(batch, tmp_path):
    results = Compiler(MI355X).compile_batch(
        [
            CompileTask("no_gpu_abort", "flydsl", abort_no_rocm_device, role="baseline"),
            CompileTask("other_abort", "flydsl", abort_unexpected, role="baseline"),
        ],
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
        return CompileResult("probe", "flydsl", "fallback", reason="missing specialization")
    return CompileResult("probe", "flydsl", "requested", calls=1)


def test_a_successful_worker_without_native_requests_cannot_claim_verification(batch):
    outcomes, _ = batch([CompileTask("probe", "flydsl", no_native_launch)], workers=1)
    assert outcomes["probe"].status == "fallback"


def no_native_launch(compiler):
    return CompileResult("probe", "flydsl", "requested", calls=1)


def test_a_hip_build_marker_without_the_library_cannot_count_as_a_build(monkeypatch, tmp_path):
    from aklr.core.jit import hip_extension

    def missing(*args):
        (tmp_path / "built").touch()
        return tmp_path / "missing.so"

    monkeypatch.setattr(hip_extension, "load_library", missing)
    schema = OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")
    with pytest.raises(RuntimeError, match="missing.so"):
        Compiler(MI355X).compile_hip(schema)

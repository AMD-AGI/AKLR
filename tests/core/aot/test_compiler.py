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
from aklr.core.aot.compiler import Compiler, CompileTask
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
    library = compiler.compile_hip(schema)

    monkeypatch.setattr(DeviceTarget, "current", classmethod(lambda cls, device=None: MI355X))
    runnable = HipBuilder().build(schema)
    assert runnable.metadata.misc["library"] == str(library)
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
    kernel = Compiler(MI355X).compile_triton(zero_source(), options=options)

    assert kernel.hash == direct.hash
    same_arch = Compiler(MI355X).compile_triton(zero_source(), options={**options, "arch": "gfx950"})
    assert same_arch.hash == direct.hash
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
    base = compiler.compile_triton(zero_source(), options={"num_warps": 4})
    block = compiler.compile_triton(zero_source(block=64), options={"num_warps": 4})
    undivisible = compiler.compile_triton(zero_source(divisible=False), options={"num_warps": 4})
    warps = compiler.compile_triton(zero_source(), options={"num_warps": 8})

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


def launch(compiler, kernel, *, dtype=torch.float32, n=1024, stride=1, block=256, num_warps=4, offset=0):
    """``kernel``'s launch on the GPU tensors (FakeTensors) of the compiler's Triton context: the kernel compiled."""
    with compiler.triton_compile_context():
        x = torch.empty(n * stride + offset, dtype=dtype, device="cuda")[offset:]
        y, out = (torch.empty(n, dtype=dtype, device="cuda") for _ in range(2))
        return kernel[(4,)](x, y, out, n, stride, BLOCK=block, num_warps=num_warps)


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
    launched = launch(compiler, add_kernel.fn)
    explicit = compiler.compile_triton(ast_source(add_kernel.fn), options={"num_warps": 4})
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
    first = launch(compiler, add_kernel.fn)
    launch(compiler, triton.jit(add_kernel.fn.fn))
    started = time.perf_counter()
    reloaded = launch(compiler, triton.jit(add_kernel.fn.fn))
    elapsed = time.perf_counter() - started
    assert reloaded.hash == first.hash
    assert add_kernel.compiles == [(first.hash, False), (first.hash, True), (first.hash, True)]
    assert elapsed < 0.05, elapsed


@pytest.mark.parametrize(
    ("change", "explicit"),
    [
        ({"n": 1000}, {"n": 1000}),
        ({"dtype": torch.float16}, {"dtype": "fp16"}),
        ({"block": 128}, {"block": 128}),
        ({"offset": 1}, {"aligned": (1, 2)}),
        ({"stride": 2}, None),
        ({"num_warps": 8}, None),
    ],
    ids=["shape", "dtype", "constexpr", "unaligned pointer", "stride other than 1", "num_warps"],
)
def test_each_axis_of_a_launch_compiles_its_own_specialization(add_kernel, change, explicit):
    compiler = Compiler(MI355X)
    base = launch(compiler, add_kernel.fn)
    changed = launch(compiler, add_kernel.fn, **change)
    assert changed.hash != base.hash
    if explicit is not None:
        assert changed.hash == compiler.compile_triton(ast_source(add_kernel.fn, **explicit)).hash
    assert [hit for _, hit in add_kernel.compiles] == [False, False] + [True] * (explicit is not None)


def test_a_gpu_tensor_of_the_triton_context_has_the_alignment_of_the_gpus_allocator():
    pytest.importorskip("triton")

    compiler = Compiler(MI355X)
    with compiler.triton_compile_context():
        tensors = [torch.empty(size, device="cuda") for size in (3, 1000, 7)]
        pointers = [tensor.data_ptr() for tensor in tensors]
        view = tensors[1][1:].data_ptr()
        empty = torch.empty(0, device="cuda").data_ptr()
    assert all(pointer % 256 == 0 for pointer in pointers) and len(set(pointers)) == 3
    assert view == pointers[1] + 4 and empty == 0


def test_the_triton_context_restores_the_driver_and_data_ptr_it_replaced():
    pytest.importorskip("triton")
    from triton.runtime.driver import driver

    data_ptr = torch.Tensor.data_ptr
    with pytest.raises(LookupError), Compiler(MI355X).triton_compile_context():
        assert driver.active.get_current_target().arch == "gfx950"
        assert driver.active.utils.get_device_properties(0)["multiprocessor_count"] == 256
        raise LookupError("the body failed")
    assert torch.Tensor.data_ptr is data_ptr
    # no GPU here: Triton finds no driver of its own, as before the context
    with pytest.raises(RuntimeError, match="active drivers"):
        driver.active.get_current_target()


def test_an_autotuned_kernel_compiles_every_config_on_the_cpu_and_keeps_no_cpu_timing(add_kernel):
    import triton

    tl = triton.language

    @triton.autotune(
        configs=[triton.Config({"BLOCK": 64}, num_warps=4), triton.Config({"BLOCK": 128}, num_warps=8)],
        key=["n"],
    )
    @triton.jit
    def fill(out, n, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        tl.store(out + offsets, 1.0, mask=offsets < n)

    with Compiler(MI355X).triton_compile_context():
        out = torch.empty(1024, device="cuda")
        fill[(8,)](out, 1024)
    assert [hit for _, hit in add_kernel.compiles] == [False, False]
    assert len(list(add_kernel.cache.rglob("fill.hsaco"))) == 2
    assert not list(add_kernel.cache.rglob("*.autotune.json"))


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
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    return built


def test_an_aiter_module_builds_once_into_aiters_jit_dir(aiter_build, tmp_path):
    compiler = Compiler(MI355X)
    assert compiler.compile_aiter_module("module_moe_asm") == tmp_path / "module_moe_asm.so"
    assert compiler.compile_aiter_module("module_moe_asm") == tmp_path / "module_moe_asm.so"
    assert aiter_build == ["module_moe_asm"]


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
    """A replay that files one compiled kernel into Triton's cache as Triton does, a temporary replaced, beside
    its lock."""
    entry = Path(os.environ["TRITON_CACHE_DIR"], "KEY")
    entry.mkdir(parents=True, exist_ok=True)
    (entry / "k.hsaco.tmp").write_bytes(b"\x7fELF")
    os.replace(entry / "k.hsaco.tmp", entry / "k.hsaco")
    (entry / "k.lock").write_text("")
    return {"calls": 1, "fallbacks": []}


def read_an_artifact(compiler):
    """A replay whose kernel Triton's cache already holds."""
    Path(os.environ["TRITON_CACHE_DIR"], "KEY", "k.hsaco").read_bytes()
    return {"calls": 1, "fallbacks": []}


def compiled_nothing(compiler):
    """A replay whose calls returned but compiled nothing, whatever it wrote elsewhere."""
    Path(os.environ["OUTSIDE_THE_CACHES"]).write_text("not a compiled kernel")
    return {"calls": 2, "fallbacks": []}


def left_to_the_gpu(compiler):
    return {"calls": 0, "fallbacks": ["the Candidate did not build on the CPU: needs the GPU runtime"]}


def broke(compiler):
    raise RuntimeError("the replay broke")


def appended(compiler, name):
    with open(os.environ["ORDER_FILE"], "a") as order:
        order.write(name + "\n")
    return {"calls": 1, "fallbacks": []}


@pytest.fixture
def batch(monkeypatch, tmp_path):
    """compile_batch with Triton's cache a temporary directory and this checkout importable by its workers."""
    monkeypatch.setenv("PYTHONPATH", str(REPOSITORY))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton"))
    monkeypatch.setenv("OUTSIDE_THE_CACHES", str(tmp_path / "outside.txt"))
    monkeypatch.setenv("GPU_ARCHS", "gfx950")
    monkeypatch.setenv("AITER_JIT_DIR", str(tmp_path / "aiter-jit"))

    def run(tasks, **options):
        caches = {"triton": tmp_path / "triton"}
        report = Compiler(MI355X).compile_batch(
            tasks, cache_dirs=caches, scratch=tmp_path / "scratch", **options
        )
        return {outcome.key: outcome for outcome in report.outcomes}, report

    return run


def test_a_replay_is_compiled_only_by_the_artifacts_it_filed_and_cached_by_those_it_reused(batch, tmp_path):
    outcomes, report = batch(
        [CompileTask("wrote", "replay", wrote_an_artifact, covers=("a.json",))], workers=1
    )
    wrote = outcomes["wrote"]
    assert (wrote.status, wrote.written, wrote.reused, wrote.covers) == ("compiled", 1, 0, ("a.json",))
    assert report.workers == 1
    outcomes, _ = batch([CompileTask("read", "replay", read_an_artifact)], workers=1)
    assert (outcomes["read"].status, outcomes["read"].written, outcomes["read"].reused) == ("cached", 0, 1)
    outcomes, _ = batch([CompileTask("nothing", "replay", compiled_nothing)], workers=1)
    nothing = outcomes["nothing"]
    assert (nothing.status, nothing.written, nothing.reused, nothing.calls) == ("fallback", 0, 0, 2)
    assert "no compiled artifact" in nothing.reason
    assert (tmp_path / "outside.txt").is_file()


def test_a_replay_that_leaves_its_calls_to_the_gpu_says_why_and_one_that_breaks_fails(batch):
    outcomes, report = batch(
        [CompileTask("left", "replay", left_to_the_gpu), CompileTask("broke", "replay", broke)], workers=2
    )
    assert outcomes["left"].status == "fallback"
    assert outcomes["left"].fallbacks == ("the Candidate did not build on the CPU: needs the GPU runtime",)
    assert "needs the GPU runtime" in outcomes["left"].reason
    assert outcomes["broke"].status == "failed" and "the replay broke" in outcomes["broke"].reason
    assert report.counts()["fallback"] == 1 and report.counts()["failed"] == 1
    assert report.as_dict()["statuses"]["failed"] == 1


def test_a_batch_runs_its_heaviest_tasks_first_each_key_once(batch, monkeypatch, tmp_path):
    order = tmp_path / "order"
    monkeypatch.setenv("ORDER_FILE", str(order))
    tasks = [
        CompileTask("light", "replay", partial(appended, name="light"), cost=1),
        CompileTask("heavy", "replay", partial(appended, name="heavy"), cost=float("inf")),
        CompileTask("middle", "replay", partial(appended, name="middle"), cost=5),
        CompileTask("middle", "replay", partial(appended, name="again"), cost=5),
    ]
    outcomes, _ = batch(tasks, workers=1)
    assert order.read_text().split() == ["heavy", "middle", "light"]
    assert {"heavy", "light", "middle"} <= set(outcomes) and "again" not in order.read_text()


def test_a_batch_past_its_budget_starts_nothing_and_says_so(batch, tmp_path):
    outcomes, _ = batch([CompileTask("late", "replay", wrote_an_artifact)], workers=1, budget_secs=0)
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
    batch([CompileTask("wrote", "replay", wrote_an_artifact)], workers=1)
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
    return {"calls": 1, "fallbacks": []}


# An ahead-of-time command noting when it ran and the build jobs it was given, then filing a FlyDSL kernel.
TIMED_COMMAND = """
import json, os, sys, time
from pathlib import Path
started = time.time()
time.sleep(1.5)
kernel = Path(os.environ["FLYDSL_RUNTIME_CACHE_DIR"], "k", "kernel.pkl")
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
    commands = [
        CompileTask(
            f"command {index}", "command", (sys.executable, "-c", TIMED_COMMAND, str(tmp_path / f"{index}"))
        )
        for index in range(4)
    ]
    caches = {"triton": tmp_path / "triton", "flydsl-runtime": tmp_path / "flydsl"}
    report = Compiler(MI355X).compile_batch(
        [*commands, CompileTask("light", "replay", noted_threads)],
        cache_dirs=caches,
        scratch=tmp_path / "scratch",
    )
    assert report.workers == 14
    notes = [json.loads((tmp_path / f"{index}").read_text()) for index in range(4)]
    assert {note["jobs"] for note in notes} == {"56"}
    assert most_at_once([(note["started"], note["ended"]) for note in notes]) == 2
    assert (tmp_path / "threads").read_text() == "8"


def test_a_command_meeting_its_kernel_already_in_the_cache_reused_it(batch, tmp_path):
    cached = tmp_path / "flydsl" / "k" / "kernel.pkl"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"kernel")
    command = (sys.executable, "-c", TIMED_COMMAND, str(tmp_path / "note"))
    caches = {"triton": tmp_path / "triton", "flydsl-runtime": tmp_path / "flydsl"}
    report = Compiler(MI355X).compile_batch(
        [CompileTask("command", "command", command)],
        cache_dirs=caches,
        workers=1,
        scratch=tmp_path / "scratch",
    )
    outcome = next(outcome for outcome in report.outcomes if outcome.key == "command")
    assert (outcome.status, outcome.written, outcome.reused) == ("cached", 0, 1), outcome


def test_a_file_in_a_cache_inside_another_counts_for_the_inner_cache(batch, monkeypatch, tmp_path):
    outer, inner = tmp_path / "cache", tmp_path / "cache" / "triton"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(inner))
    report = Compiler(MI355X).compile_batch(
        [CompileTask("wrote", "replay", wrote_an_artifact)],
        cache_dirs={"tvm-ffi": outer, "triton": inner},
        workers=1,
        scratch=tmp_path / "scratch",
    )
    outcome = next(outcome for outcome in report.outcomes if outcome.key == "wrote")
    assert (outcome.status, outcome.written) == ("compiled", 1), outcome


needs_the_dry_run = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in ("aiter", "flydsl", "triton")),
    reason="needs aiter's FlyDSL dry run, flydsl and triton",
)


@needs_the_dry_run
def test_a_replay_compiles_its_triton_launch_and_every_flydsl_stage_in_the_dry_run(
    batch, tmp_path, monkeypatch
):
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path / "flydsl"))
    caches = {"triton": tmp_path / "triton", "flydsl-runtime": tmp_path / "flydsl"}
    calls = importlib.import_module("tests.core.aot.compile_only_calls")
    task = CompileTask("stages", "replay", calls.triton_and_two_flydsl_stages)
    report = Compiler(MI355X).compile_batch(
        [task], cache_dirs=caches, workers=1, scratch=tmp_path / "scratch"
    )
    outcome = next(outcome for outcome in report.outcomes if outcome.key == "stages")
    assert (outcome.status, outcome.calls, outcome.fallbacks) == ("compiled", 3, ()), outcome
    assert list((tmp_path / "triton").rglob("zero.hsaco"))
    stages = {path.parent.name for path in (tmp_path / "flydsl").rglob("*.pkl")}
    assert {name.split("_")[0] for name in stages} >= {"first", "second"}, stages


@needs_the_dry_run
def test_the_runtime_helpers_compile_into_tritons_and_tvm_ffis_caches(batch, tmp_path, monkeypatch):
    monkeypatch.setenv("TVM_FFI_CACHE_DIR", str(tmp_path / "tvm-ffi"))
    caches = {"triton": tmp_path / "triton", "tvm-ffi": tmp_path / "tvm-ffi"}
    task = CompileTask("runtime helpers", "runtime_helpers")
    report = Compiler(MI355X).compile_batch(
        [task], cache_dirs=caches, workers=1, scratch=tmp_path / "scratch"
    )
    outcome = next(outcome for outcome in report.outcomes if outcome.key == "runtime helpers")
    assert outcome.status == "compiled" and not outcome.fallbacks, outcome
    assert list((tmp_path / "triton").rglob("_flush_l2_cache_kernel.hsaco"))

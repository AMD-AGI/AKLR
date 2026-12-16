# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from aklr.core.aot.compiler import Compiler
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import HipBuilder
from tests.op_case import HIP_GEMM_KERNEL_SOURCE, OpCase

MI355X = DeviceTarget.from_names("gfx950", "MI355X")


def test_importing_and_constructing_a_compiler_loads_no_torch_triton_aiter_or_validation():
    code = (
        "import sys\n"
        "import aklr.core.aot\n"
        "import aklr.core.aot.compiler\n"
        "from aklr.core.aot import Compiler\n"
        "from aklr.core.platform.device import DeviceTarget\n"
        "Compiler(DeviceTarget.from_names('gfx950', 'MI355X'))\n"
        "print(sorted(m for m in ('torch', 'triton', 'aiter', 'aklr.core.validation') if m in sys.modules))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "[]"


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


def baselined(*modules):
    return SimpleNamespace(baseline=SimpleNamespace(aiter_modules=modules))


def test_the_aiter_modules_of_several_baselines_build_each_once_each_baselines_heaviest_first():
    schemas = [
        baselined("module_a", "module_shared"),
        baselined("module_b", "module_shared", "module_c"),
        SimpleNamespace(baseline=object()),
        baselined("module_a", "module_shared"),
    ]
    assert Compiler(MI355X).aiter_modules(schemas) == ["module_a", "module_b", "module_shared", "module_c"]


def test_the_mega_moe_baseline_builds_the_aiter_modules_of_its_fused_moe_fallback_only_on_one_rank():
    compiler = Compiler(MI355X)
    fused_moe = ["module_moe_asm", "module_quant", "module_moe_opus", "module_moe_fmoe_asm"]
    assert compiler.aiter_modules([OpCase.of("mega_moe@1.0").schema()]) == fused_moe
    assert compiler.aiter_modules([mega_moe_on(8)]) == []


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


def mega_moe_on(ranks):
    """A toy MegaMoE schema on ``ranks``, at DeepSeek-V4-Pro's shape."""
    case = OpCase.of("mega_moe@1.0")
    axes = {"model_dim": 7168, "n_experts": 48, "topk": 6, "inter_dim": 3072}
    attrs = case.point.attrs | {"ep_size": ranks}
    return OpCase(case.point.model_copy(update={"attrs": attrs, "axes": case.point.axes | axes})).schema()


def test_the_mega_moe_baseline_compiles_ahead_by_aiters_aot_at_its_point_capacity_and_quant(monkeypatch):
    schema = mega_moe_on(8)
    command = Compiler(MI355X).mega_moe_command(schema, schema.workloads[0].axes)
    assert command == (
        sys.executable,
        *("-m", "aiter.aot.flydsl.mega_moe", "--world-size", "8", "--experts-per-rank", "48", "--topk", "6"),
        *("--model-dim", "7168", "--inter-dim", "3072", "--swiglu-limit", "10.0", "--mtpr", "8192"),
        *("--quant", "a8w4"),
    )
    monkeypatch.setattr(type(schema.baseline), "max_tokens_per_rank", 4096)
    monkeypatch.setattr(type(schema.baseline), "quant", "a4w4")
    command = Compiler(MI355X).mega_moe_command(schema, schema.workloads[0].axes)
    assert command[-4:] == ("--mtpr", "4096", "--quant", "a4w4")


@pytest.mark.parametrize(
    ("schema", "match"),
    [
        (OpCase.of("gemm@1.0").schema(), r"gemm@1.0 on 1 ranks: "),
        (mega_moe_on(1), r"mega_moe@1.0 on 1 ranks: "),
        (mega_moe_on(2), r"mega_moe@1.0 on 2 ranks: "),
    ],
    ids=["another baseline", "one rank", "two ranks"],
)
def test_only_the_mega_moe_baseline_on_8_ranks_has_aiters_mega_moe_aot(schema, match):
    with pytest.raises(ValueError, match=match + r"aiter's MegaMoE AOT compiles only aiter's MegaMoE on 8"):
        Compiler(MI355X).mega_moe_command(schema, schema.workloads[0].axes)

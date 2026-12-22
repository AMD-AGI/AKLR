# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import torch

from aklr.core.aot import CacheMiss, NeedsGpu, Toolchain
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import BuilderRegistry
from aklr.core.runtime.builder.builder import HipBuilder
from tests.op_case import HIP_GEMM_KERNEL_SOURCE, OpCase

_TARGET = DeviceTarget.from_names("gfx950", "MI355X")
_FILL_LAUNCHER_SOURCE = """\
import flydsl.compiler as flyc
import flydsl.expr as fx


@flyc.kernel
def fill(x: fx.Tensor):
    x[fx.block_idx.x] = fx.Float32(1.0)


@flyc.jit
def launch(x: fx.Tensor, blocks: fx.Constexpr[int]):
    fill(x).launch(grid=(blocks, 1, 1), block=(1, 1, 1))
"""


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Every toolchain's cache under a directory of the test's own."""
    for name, value in Toolchain.cache_env(tmp_path).items():
        monkeypatch.setenv(name, value)
    env.reset_cache()
    yield tmp_path
    env.reset_cache()


class TestGpuHost:
    def test_host_code_sees_the_target(self) -> None:
        other = DeviceTarget.from_names("gfx942", "MI300X")
        with Toolchain.resolve("hip").compile_only(other):
            assert DeviceTarget.current("cuda:0") == other
            with Toolchain.resolve("hip").compile_only(_TARGET):
                assert DeviceTarget.current() == _TARGET
                assert torch.cuda.get_device_properties("cuda:0").multi_processor_count == 256
                with torch.cuda.device(torch.device("cuda:0")):
                    torch.cuda.synchronize()
            assert DeviceTarget.current("cuda:0") == other

    @pytest.mark.parametrize("device", ["cuda", "cuda:0", 0, torch.device("cuda", 0)], ids=repr)
    def test_a_tensor_is_the_gpus_and_its_memory_the_cpus(self, device: str | int | torch.device) -> None:
        with Toolchain.resolve("hip").compile_only(_TARGET):
            tensor = torch.zeros(1, device=device).to(torch.device("cuda"))
            assert tensor.is_cuda
            assert tensor.device == torch.device("cuda:0")
            assert tensor.new_ones(1, device=tensor.device).item() == 1
        assert tensor.device == torch.device("cpu")
        assert not tensor.is_cuda

    def test_every_language_knows_the_target(self) -> None:
        with Toolchain.resolve("hip").compile_only(_TARGET):
            properties = torch.cuda.get_device_properties(0)
            assert (properties.major, properties.minor) == (9, 5)
            assert os.environ["FLYDSL_GPU_ARCH"] == "gfx950"

    def test_a_custom_op_launches_only_if_it_writes_tensors(self) -> None:
        loaded = []
        library = torch.library.Library("aklr_test_host", "DEF")
        library.define("launch(Tensor x, Tensor(a!) out) -> ()")
        library.define("workspace_size(Tensor x) -> int")
        library.define("load(Tensor dummy, str module) -> ()")
        library.impl("launch", lambda x, out: pytest.fail("launched"), "CompositeExplicitAutograd")
        library.impl("load", lambda dummy, module: loaded.append(module), "CompositeExplicitAutograd")
        library.impl("workspace_size", lambda x: x.numel(), "CompositeExplicitAutograd")
        with Toolchain.resolve("hip").compile_only(_TARGET):
            torch.ops.aklr_test_host.launch(torch.empty(4), torch.empty(4))
            assert torch.ops.aklr_test_host.workspace_size(torch.empty(4)) == 4
            torch.ops.aklr_test_host.load(torch.empty(1), "module")
        assert loaded == ["module"]

    def test_host_code_cannot_read_the_integers_a_launch_would_write(self) -> None:
        library = torch.library.Library("aklr_test_plan", "DEF")
        library.define("plan(Tensor(a!) sizes, Tensor(b!) work) -> ()")
        library.impl("plan", lambda sizes, work: pytest.fail("launched"), "CompositeExplicitAutograd")
        sizes, other = torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32)
        with Toolchain.resolve("hip").compile_only(_TARGET):
            torch.ops.aklr_test_plan.plan(sizes, torch.empty(4))
            assert other.tolist() == [0, 0, 0, 0]
            assert sizes.view(2, 2).shape == (2, 2)
            for read in (torch.Tensor.tolist, lambda plan: plan[0].item(), lambda plan: bool(plan[0])):
                with pytest.raises(NeedsGpu, match="aklr_test_plan.plan"):
                    read(sizes.cpu().view(-1))

    def test_a_custom_op_that_launches_answers_tensors_of_its_fakes_shape(self) -> None:
        library = torch.library.Library("aklr_test_fake", "DEF")
        library.define("quantize(Tensor(a!) x, int group) -> (Tensor, Tensor)")
        library.impl("quantize", lambda x, group: pytest.fail("launched"), "CompositeExplicitAutograd")

        @torch.library.register_fake("aklr_test_fake::quantize", lib=library)
        def _(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor]:
            return x.new_empty(x.shape, dtype=torch.int8), x.new_empty(x.numel() // group)

        with Toolchain.resolve("hip").compile_only(_TARGET):
            quantized, scale = torch.ops.aklr_test_fake.quantize(torch.empty(4, 32), 32)
        assert (type(quantized), quantized.shape, quantized.dtype) == (torch.Tensor, (4, 32), torch.int8)
        assert (scale.shape, scale.device) == ((4,), torch.device("cpu"))

    def test_a_custom_op_allocates_the_cpus_memory(self) -> None:
        library = torch.library.Library("aklr_test_alloc", "DEF")
        library.define("scratch(int n) -> Tensor")
        library.impl("scratch", lambda n: torch.empty(n, device="cuda"), "CompositeExplicitAutograd")
        with Toolchain.resolve("hip").compile_only(_TARGET):
            scratch = torch.ops.aklr_test_alloc.scratch(4)
        assert scratch.device == torch.device("cpu")

    def test_host_code_finds_the_getter_of_a_tensors_device(self) -> None:
        with Toolchain.resolve("hip").compile_only(_TARGET):
            assert torch.Tensor.device.__get__(torch.empty(1)) == torch.device("cuda:0")
            assert torch.Tensor.is_cuda.__get__(torch.empty(1))

    def test_a_torch_op_writing_floats_into_out_is_a_launch(self) -> None:
        ones = torch.ones(2, 2)
        floats, integers = torch.zeros(2, 2), torch.zeros(2, dtype=torch.int64)
        with Toolchain.resolve("hip").compile_only(_TARGET):
            assert torch.matmul(ones, ones, out=floats) is floats
            torch.add(integers, 1, out=integers)
        assert floats.tolist() == [[0, 0], [0, 0]]
        assert integers.tolist() == [1, 1]

    def test_pinned_memory_is_plain_memory(self) -> None:
        with Toolchain.resolve("hip").compile_only(_TARGET):
            assert torch.empty(4, pin_memory=True).pin_memory().shape == (4,)

    def test_a_model_of_unknown_size_is_refused(self) -> None:
        unknown = DeviceTarget.from_names("gfx950", "MI999X")
        with (
            pytest.raises(ValueError, match="compute units of gfx950/MI999X"),
            Toolchain.resolve("hip").compile_only(unknown),
        ):
            pass


class TestTriton:
    @pytest.fixture
    def launch(self) -> Callable[..., None]:
        """Host code launching a kernel its process has not compiled yet."""
        triton = pytest.importorskip("triton")

        def fill(x, n: triton.language.constexpr):
            triton.language.store(x + triton.language.arange(0, n), 1.0)

        def call(n: int = 16) -> None:
            triton.jit(fill)[(3,)](torch.empty(64), n)

        return call

    def test_a_call_compiles_into_the_cache_and_does_not_launch(
        self, launch: Callable[..., None], cache: Path
    ) -> None:
        launches = []
        with Toolchain.resolve("triton").compile_only(_TARGET, lambda *launch: launches.append(launch)):
            launch()
        ((kernel, grid, args),) = launches
        assert grid == (3, 1, 1)
        assert args[0].shape == (64,)
        assert "gfx950" in kernel.asm["amdgcn"]
        assert list(cache.rglob("fill.hsaco"))

    def test_require_accepts_what_was_compiled_and_nothing_else(self, launch: Callable[..., None]) -> None:
        toolchain = Toolchain.resolve("triton")
        with toolchain.compile_only(_TARGET):
            launch()
        with toolchain.compile_only(_TARGET), toolchain.require():
            launch()
            with pytest.raises(CacheMiss, match="fill"):
                launch(32)


class TestFlyDSL:
    @pytest.fixture
    def launcher(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], Callable[..., None]]:
        """Makes a launcher its process has not compiled yet."""
        pytest.importorskip("flydsl")

        # FlyDSL reads a launcher's source from its file
        (tmp_path / "fill_launcher.py").write_text(_FILL_LAUNCHER_SOURCE)
        monkeypatch.syspath_prepend(tmp_path)

        def make() -> Callable[..., None]:
            monkeypatch.delitem(sys.modules, "fill_launcher", raising=False)
            return importlib.import_module("fill_launcher").launch

        return make

    def test_flyc_compile_answers_a_callable_that_does_not_launch(
        self, launcher: Callable[[], Callable[..., None]], cache: Path
    ) -> None:
        import flydsl.compiler as flyc

        with Toolchain.resolve("flydsl").compile_only(_TARGET):
            compiled = flyc.compile(launcher(), torch.empty(8), 8)
            assert compiled(torch.empty(8), 8) is None
        assert any(path.is_file() for path in cache.rglob("launch/*"))

    def test_require_accepts_what_was_compiled_and_nothing_else(
        self, launcher: Callable[[], Callable[..., None]]
    ) -> None:
        toolchain = Toolchain.resolve("flydsl")
        with toolchain.compile_only(_TARGET):
            launcher()(torch.empty(8), 4)
        with toolchain.compile_only(_TARGET), toolchain.require():
            launcher()(torch.empty(8), 4)
            with pytest.raises(CacheMiss, match="launch"):
                launcher()(torch.empty(8), 8)


class TestHip:
    def test_require_accepts_what_was_built_and_nothing_else(self, hip_compiler: list[str]) -> None:
        toolchain = Toolchain.resolve("hip")
        case = OpCase.of("gemm@1.0")
        schema = case.schema(HIP_GEMM_KERNEL_SOURCE, language="hip")
        other = case.schema(HIP_GEMM_KERNEL_SOURCE + "// other\n", language="hip")
        with toolchain.compile_only(_TARGET):
            BuilderRegistry([HipBuilder()]).build(schema)
        with toolchain.compile_only(_TARGET), toolchain.require():
            BuilderRegistry([HipBuilder()]).build(schema)
            with pytest.raises(CacheMiss, match="aklr_hip_"):
                BuilderRegistry([HipBuilder()]).build(other)
        assert len(hip_compiler) == 1

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from aklr.core.aot import CacheMiss, Outcome, Toolchain
from aklr.core.platform import env
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import BuilderRegistry
from aklr.core.runtime.builder.builder import HipBuilder
from aklr.core.validation import aot
from aklr.core.validation.validators import FindingRaised
from aklr.core.validation.validators.bench import SchemaPlan, prebuilt
from aklr.core.validation.validators.workload_key import WorkloadKey
from tests.op_case import HIP_GEMM_KERNEL_SOURCE, OpCase

_TARGET = DeviceTarget.from_names("gfx950", "MI355X")
_FILL_KERNEL_SOURCE = """\
import triton
import triton.language as tl


@triton.jit
def fill(out, n: tl.constexpr):
    tl.store(out + tl.arange(0, n), 1.0)


def run(*, a, out, **_):
    fill[(1,)](out, 2 ** a.shape[0].bit_length())
"""


def _plan(contract_id: str = "gemm@1.0", language: str = "triton", **attrs: int) -> SchemaPlan:
    """The bench's plan of a schema of one workload."""
    case = OpCase.of(contract_id)
    point = case.point.model_copy(update={"attrs": case.point.attrs | attrs})
    case = OpCase(point)
    schema = case.schema(_FILL_KERNEL_SOURCE, language=language)
    calls = {str(WorkloadKey.from_workload(w)): () for w in schema.workloads}
    return SchemaPlan.untimed("schema.json", schema, calls)


class TestUnits:
    def test_a_unit_compiles_the_candidate_the_bench_calls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("triton")
        for name, value in Toolchain.cache_env(tmp_path).items():
            monkeypatch.setenv(name, value)
        env.reset_cache()
        plan = _plan()
        (tmp_path / plan.path).write_text(plan.schema.schema_text())
        (unit,), unsupported = aot.units([plan], tmp_path)
        assert (unit.name, unit.language, unsupported) == ("schema.json#0", "triton", [])
        with Toolchain.resolve("triton").compile_only(_TARGET):
            unit.run()
        assert list(tmp_path.rglob("fill.hsaco"))

    def test_a_kernel_of_several_ranks_is_unsupported(self, tmp_path: Path) -> None:
        units, (outcome,) = aot.units([_plan("mega_moe@1.0", ep_size=8)], tmp_path)
        assert units == []
        assert (outcome.status, outcome.reason) == ("unsupported", "runs on 8 ranks")

    def test_a_language_without_a_compiler_makes_no_unit(self, tmp_path: Path) -> None:
        assert aot.units([_plan(language="hsaco")], tmp_path) == ([], [])


class TestCommand:
    @pytest.mark.parametrize(
        ("status", "code"), [("built", 0), ("unsupported", 0), ("failed", 1)], ids=lambda value: str(value)
    )
    def test_only_a_failure_fails_it(
        self, empty_repo: Path, monkeypatch: pytest.MonkeyPatch, status: str, code: int
    ) -> None:
        outcome = Outcome("schema.json", status, "a reason")
        monkeypatch.setattr(aot, "build", lambda *_, **__: iter([outcome]))
        report = empty_repo / "reports" / "aot.json"
        assert aot.main(["--root", str(empty_repo / "cache"), "--report", str(report)]) == code
        (written,) = json.loads(report.read_text())
        assert (written["name"], written["status"], written["reason"]) == ("schema.json", status, "a reason")

    @pytest.mark.parametrize("status", ["built", "failed"])
    def test_it_packs_a_wheel_unless_a_kernel_failed(
        self, empty_repo: Path, monkeypatch: pytest.MonkeyPatch, status: str
    ) -> None:
        packed = []
        monkeypatch.setattr(aot, "build", lambda *_, **__: iter([Outcome("schema.json", status)]))
        monkeypatch.setattr(aot, "pack", lambda *args: packed.append(args) or empty_repo / "a.whl")
        cache, wheels = empty_repo / "cache", empty_repo / "wheels"
        aot.main(["--root", str(cache), "--wheel", str(wheels)])
        assert packed == ([(cache, _TARGET, wheels)] if status == "built" else [])


class TestPrebuilt:
    @pytest.fixture
    def candidate(
        self, hip_compiler: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Callable[[], None]:
        """Builds a kernel that is not in the cache."""
        for name, value in Toolchain.cache_env(tmp_path).items():
            monkeypatch.setenv(name, value)
        env.reset_cache()
        schema = OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip")

        def build() -> None:
            with Toolchain.resolve("hip").compile_only(_TARGET):
                BuilderRegistry([HipBuilder()]).build(schema)

        return build

    @pytest.fixture
    def report(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        outcomes = [("built.json#0", "built"), ("ranks.json", "unsupported"), ("plan.json#8", "unsupported")]
        path = tmp_path / "aot.json"
        path.write_text(json.dumps([{"name": name, "status": status} for name, status in outcomes]))
        monkeypatch.setenv("AKLR_REQUIRE_PREBUILT", str(path))
        env.reset_cache()

    def test_off_a_candidate_compiles(self, candidate: Callable[[], None], hip_compiler: list[str]) -> None:
        with prebuilt("built.json", "hip"):
            candidate()
        assert len(hip_compiler) == 1

    @pytest.mark.usefixtures("report")
    def test_on_a_miss_is_the_platforms_fault(
        self, candidate: Callable[[], None], hip_compiler: list[str]
    ) -> None:
        with pytest.raises(FindingRaised, match="platform_fault: .* is not in the kernel cache") as raised:
            with prebuilt("built.json", "hip"):
                candidate()
        assert isinstance(raised.value.__cause__, CacheMiss)
        assert hip_compiler == []

    @pytest.mark.usefixtures("report")
    @pytest.mark.parametrize(
        ("path", "language"), [("built.json", "hsaco"), ("ranks.json", "hip"), ("plan.json", "hip")]
    )
    def test_on_what_no_unit_compiles_is_left_alone(
        self, candidate: Callable[[], None], hip_compiler: list[str], path: str, language: str
    ) -> None:
        with prebuilt(path, language):
            candidate()
        assert len(hip_compiler) == 1

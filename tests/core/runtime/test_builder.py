# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

import sys

import pytest
import torch

from aklr.core.jit import hip_extension
from aklr.core.platform.device import DeviceTarget
from aklr.core.runtime.builder import (
    KERNEL_PACKAGE_PREFIX,
    BuilderRegistry,
    BuildError,
    Runnable,
)
from tests.op_case import (
    GEMM_KERNEL_SOURCE,
    HIP_GEMM_KERNEL_SOURCE,
    OpCase,
)

# an hsaco kernel is python beside its code objects: this one reads its code object and launches nothing
_HSACO_KERNEL_SOURCE = """\
from .codeobjects import GEMM


def run(*, a, b, out, **_):
    assert GEMM
    out.copy_(a @ b.mT)
"""
_HSACO_CODE_OBJECTS = {"codeobjects.py": 'GEMM = b"a code object"\n'}
_IMPORT_ERROR_KERNEL_SOURCE = "raise ImportError('no kernel')\n"
_UNBOUND = r"kernel\.py::run does not take the call keys"


class TestBuilderRegistry:
    """``build`` imports a schema's kernel as a ``Runnable``, once per content hash."""

    def test_imports_entry_point(self, builder_registry: BuilderRegistry) -> None:
        """The gemm case's schema builds to a ``Runnable`` writing ``a @ b.T`` into ``out``."""
        case = OpCase.of("gemm@1.0")
        runnable = builder_registry.build(case.schema(GEMM_KERNEL_SOURCE))
        assert isinstance(runnable, Runnable)
        call = case.call(case.inputs())
        call["out"] = torch.empty(case.contract.storage_shape_of("out", case.point), dtype=call["out_dtype"])
        runnable(**call)
        torch.testing.assert_close(call["out"], call["a"] @ call["b"].mT, rtol=0, atol=0)
        package = runnable.metadata.misc["module_name"].partition(".")[0]
        assert package in sys.modules
        builder_registry.cleanup()
        assert package not in sys.modules

    @pytest.mark.parametrize(
        ("source", "match"),
        [
            (_IMPORT_ERROR_KERNEL_SOURCE, r"cannot import kernel\.py::run"),
            ("def run(a, b):\n    return a @ b.mT\n", _UNBOUND),
            ("def run(*, a, b, out, scale, **_): ...\n", _UNBOUND),
        ],
        ids=["import_error", "without_out", "unknown_required"],
    )
    def test_build_error_leaves_no_module(
        self, builder_registry: BuilderRegistry, source: str, match: str
    ) -> None:
        """A kernel that cannot be imported or bound gives a ``BuildError`` naming its entry point, and leaves no package behind."""
        schema = OpCase.of("gemm@1.0").schema(source)
        with pytest.raises(BuildError, match=match):
            builder_registry.build(schema)
        package = f"{KERNEL_PACKAGE_PREFIX}flydsl_{schema.kernel.content_hash[:16]}"
        assert not [m for m in sys.modules if f"{m}.".startswith(f"{package}.")]

    def test_caches_by_content_hash(self, builder_registry: BuilderRegistry) -> None:
        """Two schemas with the same kernel build one ``Runnable``."""
        gemm_schema = OpCase.of("gemm@1.0").schema()
        bmm_schema = OpCase.of("bmm@1.0").schema()
        assert gemm_schema.name != bmm_schema.name
        assert builder_registry.build(gemm_schema) is builder_registry.build(bmm_schema)


@pytest.fixture
def gfx950(monkeypatch: pytest.MonkeyPatch) -> None:
    """The process's GPU is a gfx950 MI355X."""
    target = DeviceTarget.from_names("gfx950", "MI355X")
    monkeypatch.setattr(DeviceTarget, "current", classmethod(lambda cls, device=None: target))


@pytest.mark.usefixtures("gfx950")
class TestHipBuilder:
    """``build`` of a hip schema loads its library and returns its entry op."""

    def test_builds_entry_op(self, builder_registry: BuilderRegistry, hip_compiler: list[str]) -> None:
        case = OpCase.of("gemm@1.0")
        runnable = builder_registry.build(case.schema(HIP_GEMM_KERNEL_SOURCE, language="hip"))
        assert runnable.metadata.build_type == "hip"
        (package,) = hip_compiler
        assert runnable.metadata.misc["op"] == f"{package}::run"
        call = case.call(case.inputs())
        call["out"] = torch.empty(case.contract.storage_shape_of("out", case.point), dtype=call["out_dtype"])
        runnable(**call)

    @pytest.mark.parametrize(
        ("old", "new", "match"),
        [
            ('m.def("run(', 'm.def("other(', "registers no op run"),
            ("Tensor(a!) out)", "Tensor(a!) output)", "not the call keys"),
            ("Tensor(a!) out)", "Tensor out)", r"must write exactly \['out'\]"),
        ],
        ids=["no_op", "other_names", "output_not_written"],
    )
    @pytest.mark.usefixtures("hip_compiler")
    def test_build_error(self, builder_registry: BuilderRegistry, old: str, new: str, match: str) -> None:
        """A kernel whose entry op is not the call's gives a ``BuildError``."""
        source = HIP_GEMM_KERNEL_SOURCE.replace(old, new)
        assert source != HIP_GEMM_KERNEL_SOURCE
        with pytest.raises(BuildError, match=match):
            builder_registry.build(OpCase.of("gemm@1.0").schema(source, language="hip"))

    def test_a_build_that_fails_is_a_build_error(
        self, builder_registry: BuilderRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def load_library(*args: object) -> None:
            raise RuntimeError("Error building extension")

        monkeypatch.setattr(hip_extension, "load_library", load_library)
        with pytest.raises(BuildError, match=r"kernel\.hip::run: Error building extension"):
            builder_registry.build(OpCase.of("gemm@1.0").schema(HIP_GEMM_KERNEL_SOURCE, language="hip"))


class TestHsacoBuilder:
    """``build`` of an hsaco schema imports its entry beside its code objects."""

    def test_imports_the_entry_beside_its_code_objects(self, builder_registry: BuilderRegistry) -> None:
        case = OpCase.of("gemm@1.0")
        schema = case.schema(_HSACO_KERNEL_SOURCE, language="hsaco", other_sources=_HSACO_CODE_OBJECTS)
        runnable = builder_registry.build(schema)
        assert runnable.metadata.build_type == "hsaco"
        call = case.call(case.inputs())
        call["out"] = torch.empty(case.contract.storage_shape_of("out", case.point), dtype=call["out_dtype"])
        runnable(**call)
        torch.testing.assert_close(call["out"], call["a"] @ call["b"].mT, rtol=0, atol=0)

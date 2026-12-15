# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import sys

import pytest

from aklr.core.validation.validators.verify import Extraction
from tests.op_case import OpCase

_FAKE_ROCJITSU = """\
#!{python}
import os, pathlib, sys
pathlib.Path({calls!r}).write_text(" ".join(sys.argv[1:]), encoding="utf-8")
program = sys.argv[sys.argv.index("--") + 1 :]
os.execv(program[0], program)
"""

_COPY_FLYDSL = """\
import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler import from_c_void_p
from flydsl.expr import rocdl
from flydsl.expr.typing import T


def _rsrc(pointer):
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(pointer, 16))


@flyc.kernel(known_block_size=[64, 1, 1])
def copy8(out: fx.Pointer, a: fx.Pointer):
    data = rocdl.raw_ptr_buffer_load(T.bf16x8, _rsrc(a), 0, 0)
    rocdl.raw_ptr_buffer_store(fx.arith.unwrap(data), _rsrc(out), fx.Int32(0).ir_value(), fx.Int32(0).ir_value())


@flyc.jit
def launch(out: fx.Pointer, a: fx.Pointer, stream: fx.Stream = fx.Stream(None)):
    copy8(out, a).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)


def _pointer(tensor):
    return from_c_void_p(fx.BFloat16, tensor.data_ptr(), assumed_align=16)


def run(*, a, out, **_):
    launch(_pointer(out), _pointer(a), fx.Stream(torch.cuda.current_stream(a.device)))
"""


@pytest.fixture
def rocjitsu(tmp_path, monkeypatch):
    binary = tmp_path / "rocjitsu/bin/rocjitsu"
    binary.parent.mkdir(parents=True)
    calls = tmp_path / "rocjitsu.calls"
    binary.write_text(_FAKE_ROCJITSU.format(python=sys.executable, calls=str(calls)), encoding="utf-8")
    binary.chmod(0o755)
    config = tmp_path / "rocjitsu/share/rocjitsu/configs/gfx950_mi350x.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")
    return calls, config


def _extracted(root, source):
    schema = OpCase.of("gemm@1.0").schema(source)
    schema_path = f"aklr/plugins/aiter/provider/gemm/impls/flydsl/{schema.name}/{0:0>16}.json"
    (root / schema_path).parent.mkdir(parents=True)
    (root / schema_path).write_text(schema.schema_text())
    return Extraction.of_schema(root, schema_path, schema, root / "extracted", 0, 1, None)


def test_a_flydsl_kernel_that_extracts_on_the_cpu_is_not_emulated(tmp_path, rocjitsu):
    pytest.importorskip("flydsl")
    calls, _ = rocjitsu

    (extraction,) = _extracted(tmp_path, _COPY_FLYDSL)

    assert extraction.failure == ""
    assert extraction.kernel.startswith("copy8")
    assert extraction.launch["params"][:2] == [{"ptr": "out"}, {"ptr": "a"}]
    assert not calls.exists()


def test_a_flydsl_kernel_that_fails_on_the_cpu_is_retried_under_rocjitsu_with_the_arch_config(
    tmp_path, rocjitsu
):
    pytest.importorskip("flydsl")
    calls, config = rocjitsu

    (extraction,) = _extracted(
        tmp_path, 'def run(**_):\n    raise RuntimeError("No CUDA GPUs are available")\n'
    )

    assert extraction.failure == "extract: RuntimeError: No CUDA GPUs are available"
    assert calls.read_text().split()[:4] == ["--config", str(config.resolve()), "--", sys.executable]

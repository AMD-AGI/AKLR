# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

import os
import sys

import pytest

from aklr.core.contract import semantics
from aklr.core.validation.validators.verify import Extraction
from tests.op_case import OpCase

# A Triton kernel copying the routed experts' ids, an index input, to `out`.
_COPY_IDS_TRITON = """\
import triton
import triton.language as tl


@triton.jit
def copy_ids(out, ids, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, tl.load(ids + offsets, mask=mask).to(tl.bfloat16), mask=mask)


def run(*, topk_ids, out, **_):
    copy_ids[(1,)](out, topk_ids, topk_ids.numel(), BLOCK=64)
"""

# rocjitsu, mocked: it logs each call and runs the program after `--`, emulating no GPU, or fails
# without running it.
_FAKE_ROCJITSU = """\
#!{python}
import os, sys
with open({calls!r}, "a", encoding="utf-8") as calls:
    calls.write(" ".join(sys.argv[1:]) + "\\n")
if {fails!r}:
    sys.exit(1)
program = sys.argv[sys.argv.index("--") + 1 :]
os.execv(program[0], program)
"""


def _fake_rocjitsu(tmp_path, monkeypatch, *, fails):
    binary = tmp_path / "rocjitsu/bin/rocjitsu"
    binary.parent.mkdir(parents=True)
    calls = tmp_path / "rocjitsu.calls"
    binary.write_text(
        _FAKE_ROCJITSU.format(python=sys.executable, calls=str(calls), fails=fails), encoding="utf-8"
    )
    binary.chmod(0o755)
    config = tmp_path / "rocjitsu/share/rocjitsu/configs/gfx950_mi350x.json"
    config.parent.mkdir(parents=True)
    config.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")
    return calls


def _drawn_ids(schema):
    workload = schema.workloads[0]
    point = schema.point_with_contract_id(workload.axes, schema.contract_id)
    schema_json = schema.model_dump(mode="json")
    drawn = semantics.row_major_inputs(
        schema_json,
        schema_json["workloads"][0],
        schema.distributions_at(point),
        input_set="trial 0",
        device="cpu",
    )
    return drawn["topk_ids"].flatten().tolist()


def test_without_rocjitsu_a_cpu_extraction_hands_the_kernel_the_index_values_the_cpu_draws(
    tmp_path, monkeypatch
):
    pytest.importorskip("triton")
    searched = os.environ["PATH"].split(os.pathsep)
    without_rocjitsu = [path for path in searched if not os.path.exists(os.path.join(path, "rocjitsu"))]
    monkeypatch.setenv("PATH", os.pathsep.join(without_rocjitsu))
    schema = OpCase.of("fused_moe@1.0").schema(_COPY_IDS_TRITON, language="triton")
    schema_path = f"aklr/plugins/aiter/provider/fused_moe/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert (extraction.failure, extraction.kernel) == ("", "copy_ids")
    (ids,) = [array for array in extraction.launch["arrays"] if array["name"] == "topk_ids"]
    assert ids["contents"] == _drawn_ids(schema)


@pytest.mark.parametrize(
    ("fails", "message"),
    [(False, "the emulated GPU is not available"), (True, "no message")],
    ids=["emulates_no_gpu", "fails"],
)
def test_a_chunk_whose_index_values_the_emulated_gpu_fails_to_draw_is_extracted_on_the_emulated_gpu(
    tmp_path, monkeypatch, fails, message
):
    pytest.importorskip("triton")
    calls = _fake_rocjitsu(tmp_path, monkeypatch, fails=fails)
    schema = OpCase.of("fused_moe@1.0").schema(_COPY_IDS_TRITON, language="triton")
    schema_path = f"aklr/plugins/aiter/provider/fused_moe/impls/triton/{schema.name}/{0:0>16}.json"
    (tmp_path / schema_path).parent.mkdir(parents=True)
    (tmp_path / schema_path).write_text(schema.schema_text())

    (extraction,) = Extraction.of_schema(tmp_path, schema_path, schema, tmp_path / "extracted", 0, 1, None)

    assert extraction.failure.startswith("extract: the extractor exited 1: ")
    assert extraction.failure.endswith(message)
    drawing, extracting = calls.read_text().splitlines()
    assert "draw_index_inputs" in drawing
    assert "extract_workloads" in extracting

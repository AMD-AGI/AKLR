# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""op_census problems on a sample of a served point, against an AKLR stand-in, CPU only.

glm53_c16/ is cut from GLM-5.3 FP8 served by SGLang 1.0.0 (daily 8k1k recipe, concurrency 16, 8 GPUs, AKLR off): its
timing census cut to seven decode kernels; one VERIFY step of rank 0 of a shape pass (record_shapes, with_stack),
each kernel's first launch in it with its runtime call, op and Python frames; one select_experts call of fk_calls.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from op_census import cli, problems

SAMPLE = Path(__file__).parent / "glm53_c16"
MOE = {"model_dim": 6144, "n_routed": 256, "inter_dim": 256, "n_experts": 257, "gate_up_rows": 512}
FP8 = {"a": "float8_e4m3fn", "b": "float8_e4m3fn"}


def write_schema(root: Path, contract: str, name: str, const: dict, inputs: dict, rows: dict) -> None:
    """One impl schema: `rows` maps each row count of its workloads to whether that one is measured."""
    f = root / "aklr" / "plugins" / "x" / "impls" / "triton" / name / "schema.json"
    f.parent.mkdir(parents=True)
    schema = {
        "contract_id": contract,
        "name": name,
        "axes": {"m": {"type": "var"}} | {k: {"type": "const", "value": v} for k, v in const.items()},
        "inputs": {k: {"dtype": v} for k, v in inputs.items()},
        "attrs": {},
        "workloads": [{"axes": {"m": r}} | ({"speedup": 1.1} if m else {}) for r, m in rows.items()],
    }
    f.write_text(json.dumps(schema))


def test_sample_point_sets_one_problem_a_variant(tmp_path):
    aklr, out = tmp_path / "aklr", tmp_path / "out"
    moe, gemm = "deepseek_v2_fp8_moe@1.0", "gemm_a8w8_blockwise_scaled@1.0"
    write_schema(aklr, moe, "moe_bias_f32", MOE, {"correction_bias": "float32"}, {16: True, 64: False})
    # measured at 64 rows, but for a bf16 bias: not the point's router
    write_schema(aklr, moe, "moe_bias_bf16", MOE, {"correction_bias": "bfloat16"}, {64: True})
    write_schema(aklr, gemm, "gemm_b_shuffled_n2048_k2048", {"n": 2048, "k": 2048}, FP8, {64: True})
    # for an unshuffled B only: the point's B is preshuffled
    write_schema(aklr, gemm, "gemm_n2624_k6144", {"n": 2624, "k": 6144}, FP8, {64: True})
    args = ["problems", "--census", str(SAMPLE / "census.json")]
    args += ["--shape-trace", str(SAMPLE / "shape_rank0.trace.json"), "--calls", str(SAMPLE / "calls")]
    assert cli.main(args + ["--aklr", str(aklr), "--out", str(out), "--cover", "1"]) == 0

    plist = json.loads((out / "problems.json").read_text())["problems"]
    order = ["add_rows", "new_variant", "manual", "covered", "no_data", "not_a_problem"]
    assert [p["status"] for p in plist] == order

    def of(kernel: str) -> dict:
        return next(p for p in plist if p["kernels"][0]["kernel"].startswith(kernel))

    fmoe = of("aiter::fmoe")
    assert (fmoe["variant"], fmoe["rows"], fmoe["missing_rows"]) == (["moe_bias_f32"], [64], [64])
    assert fmoe["calls_doc"] == "select_experts.calls.json#calls[0]"
    assert [k["kernel"][:5] for k in fmoe["parts"]] == ["hgemm"]  # the router GEMM joins the MoE
    gemm_new = of("_gemm_a8w8_blockscale")
    assert (gemm_new["status"], gemm_new["facts"]["n"], gemm_new["facts"]["k"]) == ("new_variant", 2624, 6144)
    assert of("void ck::kernel")["variant"] == ["gemm_b_shuffled_n2048_k2048"]
    assert "dsa_backend.py" in of("_sparse_mla")["why"]  # no op around it: the call site is named
    assert of("ncclDevKernel")["status"] == "not_a_problem"
    assert (out / "problems.md").read_text().count("\n| ") == 6  # the head and five problems, no_data below


def test_kernel_of_two_shapes_gives_its_whole_share_to_each():
    def group(rows: int, n: int) -> dict:
        return {
            "launches": 1,
            "stage": "DECODE",
            "bs": rows,
            "op": "aiter::gemm_a8w8_blockscale_bpreshuffle",
            "dims": [[rows, 6144], [n, 6144]],
            "types": ["c10::Float8_e4m3fn"] * 2,
            "grid": None,
            "site": None,
            "site_chain": None,
        }

    kernel = {"name": "gemm", "op_class": "gemm", "share_of_all": 0.1, "calls_per_step": 2.0}
    hot = {"decode": [kernel | {"shapes": [group(64, 2624), group(60, 2624), group(64, 3072)]}]}
    cover = [
        {"contract": "gemm_a8w8_blockwise_scaled@1.0", "name": "g", "const": {}, "inputs": {}, "attrs": {}}
    ]
    # one problem a shape, its rows gathered, each with the kernel's whole share as a shared upper bound
    assert [
        (p["facts"]["n"], p["rows"], p["share"], p["share_shared"]) for p in problems.problems(hot, {}, cover)
    ] == [
        (2624, [60, 64], 0.0, 0.1),
        (3072, [64], 0.0, 0.1),
    ]

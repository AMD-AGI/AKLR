# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""op_census problems on synthetic shape passes against an AKLR stand-in, CPU only.

The stand-in's contracts are made up and named for what they compute: a routed MoE block (router, its score bias and
the experts) in two contracts of one signature, an experts-only MoE (its routing given), a block-scaled and a plain
GEMM, a group quant and a page-table top-k. The launches are those of the ops the rules read, with the dims, dtypes,
strides and scalar values a profiler records; a shape pass is written in SGLang's step spans or vLLM's.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from op_census import cli, coverage, problems, shapes

BF16, FP8, F32, I32 = "bfloat16", "float8_e4m3fn", "float32", "int32"
# rows, model dim, expert slots, w1 rows, intermediate, routed experts; and the routed experts a token: with the one
# shared expert fused into the last slot, the kernel runs K + 1 a token
T, D, E, G, I, R = 4, 512, 9, 256, 128, 8
K = 2


def schema(
    root: Path, contract: str, name: str, axes: dict, inputs: dict, outputs: dict, loads: list, **more
):
    """One impl schema: an axis None is var; `loads` holds (workload axes, measured)."""
    f = root / "aklr" / "plugins" / "x" / "impls" / "triton" / name / "schema.json"
    f.parent.mkdir(parents=True)
    tensors = lambda d: {k: {"shape": s, "dtype": t} for k, (s, t) in d.items()}  # noqa: E731
    s = {
        "contract_id": contract,
        "name": name,
        "axes": {k: {"type": "var"} if v is None else {"type": "const", "value": v} for k, v in axes.items()},
        "inputs": tensors(inputs),
        "outputs": tensors(outputs),
        "attrs": more.get("attrs", {}),
        "layout_variants": {"by_name": {"v": {"layouts": more.get("layouts", {})}}},
        "workloads": [{"axes": a} | ({"speedup": 1.1} if m else {}) for a, m in loads],
    }
    f.write_text(json.dumps(s))


def moe_block(root: Path, contract: str, name: str, bias: str, model_dim: int, loads: list) -> None:
    axes = {"n_tokens": None, "model_dim": model_dim, "n_routed": R, "n_experts": E, "gate_up_rows": G}
    axes |= {"inter_dim": I, "model_blocks": model_dim // 128, "gate_up_blocks": G // 128, "inter_blocks": 1}
    inputs = {
        "hidden_states": (["n_tokens", "model_dim"], BF16),
        "router_weight": (["n_routed", "model_dim"], BF16),
        "correction_bias": (["n_routed"], bias),
        "w1": (["n_experts", "gate_up_rows", "model_dim"], FP8),
        "w1_scale": (["n_experts", "gate_up_blocks", "model_blocks"], F32),
        "w2": (["n_experts", "model_dim", "inter_dim"], FP8),
        "w2_scale": (["n_experts", "model_blocks", "inter_blocks"], F32),
    }
    attrs = {"topk": K, "num_expert_group": 1, "topk_group": 1, "renormalize": True}
    layouts = {"w1": {"kind": "preshuffle"}, "w2": {"kind": "preshuffle"}}
    out = {"out": (["n_tokens", "model_dim"], BF16)}
    schema(root, contract, name, axes, inputs, out, loads, attrs=attrs, layouts=layouts)


def gemm(root: Path, contract: str, name: str, n: int, dtypes: str, loads: list, scaled=False, layouts=None):
    axes = {"m": None, "n": n, "k": D} | (
        {"scale_rows": n // 128, "scale_columns": D // 128} if scaled else {}
    )
    inputs = {"a": (["m", "k"], dtypes), "b": (["n", "k"], dtypes)}
    if scaled:
        inputs |= {
            "a_scale": (["m", "scale_columns"], F32),
            "b_scale": (["scale_rows", "scale_columns"], F32),
        }
    schema(root, contract, name, axes, inputs, {"out": (["m", "n"], BF16)}, loads, layouts=layouts or {})


def checkout(root: Path, rename=lambda c: c, tag: str = "") -> list[dict]:
    """The stand-in, its contracts named by `rename` and its variants with `tag` before their names."""
    block, other = rename("moe_block@1.0"), rename("moe_block_wide@1.0")
    moe_block(
        root, block, tag + "block_bias_f32", F32, D, [({"n_tokens": 1}, True), ({"n_tokens": T}, False)]
    )
    moe_block(root, block, tag + "block_bias_bf16", BF16, D, [({"n_tokens": T}, True)])
    moe_block(root, other, tag + "wide_bias_f32", F32, 2 * D, [({"n_tokens": T}, True)])
    axes = {
        "n_tokens": None,
        "model_dim": 2 * D,
        "n_experts": E,
        "gate_up_rows": G,
        "inter_dim": I,
        "topk": 3,
    }
    axes |= {"model_blocks": 8, "gate_up_blocks": 2, "inter_blocks": 1}
    experts = {
        "hidden_states": (["n_tokens", "model_dim"], BF16),
        "w1": (["n_experts", "gate_up_rows", "model_dim"], FP8),
        "w2": (["n_experts", "model_dim", "inter_dim"], FP8),
        "topk_weights": (["n_tokens", "topk"], F32),
        "topk_ids": (["n_tokens", "topk"], I32),
        "w1_scale": (["n_experts", "gate_up_blocks", "model_blocks"], F32),
        "w2_scale": (["n_experts", "model_blocks", "inter_blocks"], F32),
    }
    out = {"out": (["n_tokens", "model_dim"], BF16)}
    schema(root, rename("moe_experts@1.0"), tag + "experts", axes, experts, out, [({"n_tokens": T}, True)])
    shuffled = {"b": {"kind": "preshuffle"}, "a_scale": {"kind": "column_major"}}
    scaled = rename("gemm_block_scaled@1.0")
    gemm(root, scaled, tag + "scaled_b_shuffled_n256", 256, FP8, [({"m": T}, True)], True, shuffled)
    gemm(root, scaled, tag + "scaled_n256", 256, FP8, [({"m": T}, True)], True)
    gemm(root, rename("gemm@1.0"), tag + "gemm_n8", R, BF16, [({"m": T}, False)])
    quant = {"n_tokens": None, "hidden_size": D, "n_groups": D // 128}
    outputs = {"quantized": (["n_tokens", "hidden_size"], FP8), "scales": (["n_groups", "n_tokens"], F32)}
    inputs = {"x": (["n_tokens", "hidden_size"], BF16)}
    schema(root, rename("group_quant@1.0"), tag + "quant", quant, inputs, outputs, [({"n_tokens": T}, True)])
    topk = {
        "n_tokens": None,
        "n_candidates": None,
        "n_seqs": None,
        "n_starts": None,
        "n_slots": None,
        "topk": 16,
    }
    inputs = {
        "score": (["n_tokens", "n_candidates"], F32),
        "lengths": (["n_tokens"], I32),
        "page_table": (["n_seqs", "n_slots"], I32),
        "cu_seqlens": (["n_starts"], I32),
    }
    load = {"n_tokens": 1, "n_candidates": 1000, "n_seqs": 1, "n_starts": 2, "n_slots": 990}
    out = {"out": (["n_tokens", "topk"], I32)}
    schema(root, rename("page_topk@1.0"), tag + "page_topk", topk, inputs, out, [(load, True)])
    return coverage.schemas(root)


# The ops' launches as a profiler records them: (op, dims, types, strides, scalar values)
FMOE = (
    "aiter::fmoe_fp8_blockscale_g1u1",
    [[T, D], [T, D], [E, G, D], [E, D, I], [96], [96], [12], [2], [], [T, D // 128], [E, 2, 4], [E, 4, 1]],
    ["c10::BFloat16"] + ["c10::Float8_e4m3fn"] * 3 + ["int", "float", "int", "int", "Scalar"] + ["float"] * 3,
    None,
    [""] * 8 + ["3"] + [""] * 3,
)
ROUTER = ("aiter::gemm_a16w16", [[T, D], [R, D], []], ["c10::BFloat16"] * 2 + [""], None, None)
SCALED = (
    "aiter::gemm_a8w8_blockscale_bpreshuffle_ck",
    [[T, D], [256, D], [T, 4], [2, 4], [T, 256]],
    ["c10::Float8_e4m3fn"] * 2 + ["float"] * 2 + ["c10::BFloat16"],
    [[D, 1], [D, 1], [1, T], [4, 1], [256, 1]],
    None,
)
NEW_N = (
    ("aiter::gemm_a8w8_blockscale_bpreshuffle", [[T, D], [384, D], [T, 4], [3, 4]]) + SCALED[2:4] + (None,)
)
COMMS = ("record_param_comms", [[1024]], ["unsigned char"], None, None)


def group(op, dims, types, strides=None, concrete=None, site=None) -> dict:
    """A launch group as shapes.hot gives it."""
    return {"op": op, "dims": dims, "types": types, "strides": strides, "concrete": concrete} | {
        "stage": "DECODE",
        "bs": dims[0][0],
        "launches": 1,
        "site": site,
        "site_chain": site,
        "grid": None,
    }


def router_calls(framework: str, rows: int = T, bias: str = F32, top_k: int | None = None) -> dict:
    """An fk-calls/1 document of the router's call, in the framework's own argument names."""
    tensor = lambda s, t=BF16: {"shape": s, "dtype": t, "stride": [1]}  # noqa: E731
    args = {"hidden_states": tensor([rows, D]), "router_logits": tensor([rows, R])}
    groups = {"num_expert_group": 1, "topk_group": 1, "renormalize": True} | (
        {"top_k": top_k} if top_k else {}
    )
    if framework == "sglang":
        args |= {f"topk_config.{k}": v for k, v in groups.items()}
        args |= {"topk_config.correction_bias": tensor([R], bias)}
        fn = "sglang.srt.layers.moe.topk:select_experts"
    else:
        args |= groups | {"e_score_correction_bias": tensor([R], bias)}
        fn = "vllm.model_executor.layers.fused_moe.layer:FusedMoE.select_experts"
    return {"format": "fk-calls/1", "function": fn, "calls": [{"rows": rows, "site": [], "args": args}]}


def calls_of(doc: dict) -> dict:
    return {"select_experts": {c["rows"]: [c | {"_doc": "x"}] for c in doc["calls"]}}


def assess(*groups, calls=None, cover=None) -> list[dict]:
    hot = {"decode": [{"name": "k", "op_class": "other", "share_of_all": 0.1, "shapes": list(groups)}]}
    return problems.problems(hot, calls or {}, cover)


def event(cat: str, name: str, ts: int, dur: int, args=None, thread=(1, 1)) -> dict:
    """One trace event of a profiler window: a span on a thread (the host's, or the GPU's stream)."""
    return {"ph": "X", "cat": cat, "name": name, "pid": thread[0], "tid": thread[1], "ts": ts, "dur": dur} | (
        {"args": args} if args else {}
    )


@pytest.mark.parametrize("framework", ["sglang", "vllm"])
def test_a_point_sets_the_same_problems_from_either_frameworks_trace(tmp_path, framework):
    checkout(tmp_path / "aklr")
    span = "step[DECODE bs=4 toks=4]" if framework == "sglang" else "execute_context_0(0)_generation_4(4)"
    own = "sglang/srt/layers" if framework == "sglang" else "vllm/model_executor/layers"
    moe = "moe" if framework == "sglang" else "fused_moe"
    launches = [  # kernel, op launch, call site
        ("moe_experts_kernel", FMOE, f"{own}/{moe}/runner.py(9): run"),
        ("router_gemm_kernel", ROUTER, f"{own}/{moe}/router.py(12): route"),
        ("ck_scaled_gemm_kernel", SCALED, f"{own}/linear.py(30): forward"),
        ("scaled_gemm_kernel", NEW_N, f"{own}/linear.py(30): forward"),
        ("allreduce_kernel", COMMS, None),
        ("attention_kernel", None, f"{own}/attention/backend.py(40): forward"),
    ]
    events = [event("user_annotation", span, 0, 10_000)]
    for i, (kernel, launch, site) in enumerate(launches, 1):
        ts, ext = 100 * i, {"External id": i}
        if launch:
            keys = ("Input Dims", "Input type", "Input Strides", "Concrete Inputs")
            events.append(event("cpu_op", launch[0], ts, 50, ext | dict(zip(keys, launch[1:]))))
        if site:
            events.append(event("python_function", site, ts - 5, 80))
        events.append(
            event("cuda_runtime", "launch", ts + 10, 5, {"correlation": i} | (ext if launch else {}))
        )
        events.append(event("kernel", kernel, ts + 20, 10, {"correlation": i}, thread=(0, 7)))
    (tmp_path / "shape.json").write_text(json.dumps({"traceEvents": events}))
    names = [k for k, *_ in launches] + ["copy_kernel"]  # the last not launched in the shape pass
    kernels = [
        {"phase": "decode", "op_class": "communication" if "allreduce" in k else "other", "name": k}
        | {"share_of_phase": 1 / len(names), "share_of_all": 1 / len(names), "calls_per_step": 1.0}
        for k in names
    ]
    (tmp_path / "census.json").write_text(json.dumps({"kernels": kernels}))
    (tmp_path / "calls").mkdir()
    (tmp_path / "calls" / "router.calls.json").write_text(json.dumps(router_calls(framework)))
    files = {"--census": "census.json", "--shape-trace": "shape.json", "--calls": "calls", "--aklr": "aklr"}
    args = [x for k, v in (files | {"--out": "out"}).items() for x in (k, str(tmp_path / v))]
    assert cli.main(["problems", *args, "--cover", "1"]) == 0

    plist = json.loads((tmp_path / "out" / "problems.json").read_text())["problems"]
    assert [p["status"] for p in plist] == [
        "add_rows",
        "new_variant",
        "manual",
        "covered",
        "no_data",
        "not_a_problem",
    ]
    moe_p, new, manual, covered = plist[:4]
    assert (moe_p["contract"], moe_p["variant"], moe_p["missing_rows"]) == (
        "moe_block@1.0",
        ["block_bias_f32"],
        [T],
    )
    # its contract takes in the router and the input's quantization before the experts
    assert moe_p["scope"] == "routing+activation_quant"
    assert [k["kernel"] for k in moe_p["parts"]] == ["router_gemm_kernel"]
    assert (new["contract"], new["facts"]["n"]) == ("gemm_block_scaled@1.0", 384)
    assert "backend.py" in manual["sites"][0]  # the call site, whole, in problems.json
    assert covered["variant"] == ["scaled_b_shuffled_n256"]  # B preshuffled, A's scale column-major
    md = (tmp_path / "out" / "problems.md").read_text()
    assert md.count("\n| ") == 6  # the head and five problems
    refs = json.loads((tmp_path / "out" / "problems.json").read_text())["refs"]
    assert set(re.findall(problems.REF, md)) <= set(refs) and "backend.py" not in md


def test_moe_contract_comes_from_signatures_not_schema_order_or_names(tmp_path):
    """Two contracts share the routed block's signature: the one whose schema has the call's values is taken, in any
    schema order and under any contract names."""
    cover = checkout(tmp_path / "a")
    renamed = checkout(tmp_path / "b", lambda c: "renamed_" + c.replace("moe_block", "routed"))
    fmoe, calls = group(*FMOE), calls_of(router_calls("sglang"))
    seen = [
        [(p["status"], p["contract"], p["variant"]) for p in assess(fmoe, calls=calls, cover=c)]
        for c in (cover, cover[::-1], renamed[::-1])
    ]
    assert seen[0] == seen[1] == [("add_rows", "moe_block@1.0", ["block_bias_f32"])]
    assert seen[2] == [("add_rows", "renamed_routed@1.0", ["block_bias_f32"])]


def test_without_the_routers_call_every_candidate_is_kept_and_none_borrows(tmp_path):
    """Only the router's bias dtype tells the measured variant from the unmeasured one: without its call (or with it
    at other rows only) the problem waits for it, each candidate with its own measurements."""
    cover = checkout(tmp_path)
    fmoe = group(*FMOE)
    for calls in ({}, calls_of(router_calls("sglang", rows=2 * T))):
        (p,) = assess(fmoe, calls=calls, cover=cover)
        assert p["status"] == "needs_evidence" and "dtype:bias" in p["missing"]
        cands = {c["variant"]: c["workloads"] for c in p["candidates"]}
        assert cands == {
            "block_bias_bf16": [[{"n_tokens": T}, True]],
            "block_bias_f32": [[{"n_tokens": T}, False]],
        }
    assert "recorded at rows [8]" in p["why"]
    rows = [group(*FMOE)] + [
        group(FMOE[0], [[2 * T] + d[1:] if i in (0, 1, 9) else d for i, d in enumerate(FMOE[1])], *FMOE[2:])
    ]
    (p,) = assess(*rows, cover=cover)  # one problem, both rows, each candidate with both workloads
    assert all([w["n_tokens"] for w, _ in c["workloads"]] == [T, 2 * T] for c in p["candidates"])
    (p,) = assess(fmoe, calls=calls_of(router_calls("vllm", bias=BF16)), cover=cover)
    assert (p["status"], p["variant"]) == ("covered", ["block_bias_bf16"])


def test_coverage_is_read_on_every_axis_of_a_workload(tmp_path):
    """A group size, or a candidate count at measured rows, the schema does not have is not covered."""
    cover = checkout(tmp_path)
    for width, status in ((128, "covered"), (64, "new_variant")):
        dims = [[T, D], [T * D // width, width]]
        (p,) = assess(
            group("aiter::dynamic_per_token_scaled_quant", dims, ["c10::Float8_e4m3fn", "c10::BFloat16"]),
            cover=cover,
        )
        assert p["status"] == status
    types = ["float", "int", "int", "int", "int"]
    for n, status in ((1000, "covered"), (4000, "add_rows")):
        dims = [[1, n], [1], [1, 16], [1, n - 10], [2]]
        (p,) = assess(group("sgl_kernel::fast_topk_transform_fused", dims, types), cover=cover)
        assert p["status"] == status
    assert p["missing_workloads"] == [
        {"n_tokens": 1, "n_candidates": 4000, "n_seqs": 1, "n_starts": 2, "n_slots": 3990}
    ]


def test_each_launch_group_of_a_kernel_is_read_on_its_own(tmp_path):
    """A kernel's groups are classified one by one, then merged by contract, values and layout: a router call of
    the kernel does not hide its plain GEMM, and two layouts of one shape make two problems."""
    cover = checkout(tmp_path)
    dense = group("aiter::gemm_a16w16", [[T, D], [R, D]], ["c10::BFloat16"] * 2)
    router = group(
        "aiter::gemm_a16w16", [[2 * T, D], [R, D]], ["c10::BFloat16"] * 2, site="layers/moe/router.py"
    )
    plist = assess(dense, router, cover=cover)
    assert sorted((p["rows"], "MoE op's path" in (p["why"] or "")) for p in plist) == [
        ([T], False),
        ([2 * T], True),
    ]
    assert all(p["status"] == "add_rows" and p["share_shared"] == 0.1 for p in plist)
    plain, shuffled = (  # the first entry takes B plain by its argument isBpreshuffled, the second by its own
        group(op, [[r, D], [384, D]], ["c10::Float8_e4m3fn"] * 2, concrete=[""] * 5 + ["False"])
        for op, r in zip(
            ("aiter::gemm_a8w8_blockscale", "aiter::gemm_a8w8_blockscale_bpreshuffle"), (T, 2 * T)
        )
    )
    separate = [p["rows"] for g in (plain, shuffled) for p in assess(g, cover=cover)]
    together = assess(plain, shuffled, cover=cover)
    assert [p["rows"] for p in together] == separate == [[T], [2 * T]]
    assert {p["facts"]["layout:b"] for p in together} == {"plain", "preshuffle"}


def test_an_open_problem_says_why_it_is_open(tmp_path):
    """No rule for the op, no schema of its signature, and several contracts nothing tells apart are told apart
    (evidence missing is the router's test)."""
    cover = checkout(tmp_path)
    norm = group("aiter::add_rmsnorm", [[T, D]] * 4 + [[D]], ["c10::BFloat16"] * 5)
    assert [
        p["status"] for p in assess(group("aiter::unknown_op", [[T, D]], ["c10::BFloat16"]), cover=cover)
    ] == ["no_rule"]
    assert [p["status"] for p in assess(norm, cover=cover)] == ["no_contract"]
    gemm(tmp_path, "gemm_copy@1.0", "copy_n8", R, BF16, [({"m": T}, True)])
    (p,) = assess(group(*ROUTER[:3]), cover=coverage.schemas(tmp_path))
    assert p["status"] == "ambiguous" and [c["contract"] for c in p["candidates"]] == [
        "gemm@1.0",
        "gemm_copy@1.0",
    ]


def test_a_moe_problem_takes_in_only_the_launches_that_are_its_steps(tmp_path):
    """A launch on a MoE op's path joins the MoE problem only where its op is a step the MoE's contract takes in (a
    router GEMM: the call's rows, its model dim as K, the router's width as N) in the MoE call's step. Each group is
    judged on its own, whatever its launches: other rows, another K or N, or another op stay problems of their own."""
    cover = checkout(tmp_path)
    site = "layers/moe/router.py"

    def gemm_at(m, k, n, launches=1):
        return group("aiter::gemm_a16w16", [[m, k], [n, k]], [BF16] * 2, site=site) | {"launches": launches}

    def kernel(name, *gs):
        return {"name": name, "op_class": "other", "share_of_all": 0.1, "shapes": list(gs)}

    norm = group("aiter::add_rmsnorm", [[T, D]] * 4 + [[D]], [BF16] * 5, site=site)
    f16 = group(
        "aiter::gemm_a16w16", [[T, D], [R, D]], ["c10::Half"] * 2, site=site
    )  # the contract's router is BF16
    others = [
        kernel(f"gemm_{m}x{k}x{n}", gemm_at(m, k, n))
        for m, k, n in ((T, 2 * D, R), (T, D, 2 * R), (T, D, 8 * R))
    ]
    for launches in ((1, 5), (5, 1)):  # the router kernel's T rows are the MoE's step, its 2T rows are not
        router = kernel("router", gemm_at(T, D, R, launches[0]), gemm_at(2 * T, D, R, launches[1]))
        hot = {
            "decode": [
                kernel("experts", group(*FMOE)),
                router,
                *others,
                kernel("norm", norm),
                kernel("f16", f16),
            ]
        }
        plist = problems.problems(hot, calls_of(router_calls("sglang")), cover)
        (moe_p,) = [p for p in plist if p["family"] == "moe"]
        assert [(k["kernel"], k["group"]["dims"][0][0], k["shared"]) for k in moe_p["parts"]] == [
            ("router", T, True)
        ]
        rest = sorted((k["kernel"], p["rows"]) for p in plist if p["family"] != "moe" for k in p["kernels"])
        assert rest == [
            ("f16", [T]),
            ("gemm_4x1024x8", [T]),
            ("gemm_4x512x16", [T]),
            ("gemm_4x512x64", [T]),
            ("norm", [T]),
            ("router", [2 * T]),
        ]


def test_one_shape_at_two_call_sites_stays_two_paths_in_any_order(tmp_path):
    """Launches of one kernel and shape from a projection and from a router are two groups whatever their order (and
    the kernels'); a launch a window recorded no stack for adds no third problem."""
    cover = checkout(tmp_path)
    base = {
        "stage": "DECODE",
        "bs": T,
        "op": "aiter::gemm_a16w16",
        "dims": [[T, D], [R, D]],
        "types": [BF16] * 2,
    }
    base |= {"strides": None, "concrete": None, "grid": None}
    dense = base | {"site": ["sglang/srt/layers/linear.py(30): forward"]}
    route = base | {"site": ["sglang/srt/layers/moe/router.py(12): route"]}
    experts = {"name": "experts", "op_class": "moe", "share_of_all": 0.2, "shapes": [group(*FMOE)]}
    seen = []
    for xs in ([dense, route], [route, dense], [route, base | {"site": []}, dense]):
        kernel = {"name": "gemm_kernel", "op_class": "gemm", "share_of_all": 0.1, "shapes": shapes.groups(xs)}
        kernels = [experts, kernel][:: 1 if len(xs) == 2 else -1]
        plist = problems.problems({"decode": kernels}, calls_of(router_calls("sglang")), cover)
        seen.append(
            [
                (p["family"], p["status"], p["share"], p["share_shared"], len(p.get("parts", [])))
                for p in plist
            ]
        )
    assert (
        seen[0] == seen[1] == seen[2] == [("moe", "add_rows", 0.2, 0.0, 1), ("gemm", "add_rows", 0.0, 0.1, 0)]
    )


def test_communication_and_compute_launches_of_one_kernel_are_read_apart(tmp_path):
    cover = checkout(tmp_path)
    dense = group("aiter::gemm_a16w16", [[T, D], [R, D]], [BF16] * 2)
    comm = group("c10d::allreduce_", [[T, D]], [BF16])
    assert sorted(p["status"] for p in assess(dense, comm, cover=cover)) == ["add_rows", "not_a_problem"]
    fused = ("rmsnorm", "rms_norm", "residual_add")  # work besides the collective in the op's name: by hand
    for op in [f"custom::{x}_{y}" for x in ("fused_allreduce", "all_reduce") for y in fused]:
        assert [p["status"] for p in assess(group(op, [[T, D]], [BF16]), cover=cover)] == ["no_rule"]
    pure = group("custom::reg_all_gather_into_tensor", [[T, D]], [BF16])  # how the collective is called only
    assert [p["status"] for p in assess(pure, cover=cover)] == ["not_a_problem"]
    for name, status in (
        ("allreduce_kernel", "not_a_problem"),
        ("fused_allreduce_rmsnorm_kernel", "no_data"),
    ):
        unlaunched = {"name": name, "op_class": "communication", "share_of_all": 0.1, "shapes": []}
        assert [p["status"] for p in problems.problems({"decode": [unlaunched]}, {}, cover)] == [status]


def test_top_k_is_read_as_routed_experts_with_or_without_the_fused_shared_one(tmp_path):
    """The kernel's top-k counts the fused shared expert, a framework's top_k may or may not: the routed count a
    contract fixes is read from both, and where they disagree or neither is shown the problem waits for it."""
    cover = checkout(tmp_path)

    def fmoe(top_k):
        return group(*FMOE[:4], [""] * 8 + [str(top_k)])

    for framework, top_k in (("sglang", K + 1), ("vllm", K)):
        (p,) = assess(fmoe(K + 1), calls=calls_of(router_calls(framework, top_k=top_k)), cover=cover)
        assert (p["status"], p["variant"]) == ("add_rows", ["block_bias_f32"])
    (p,) = assess(fmoe(K + 3), calls=calls_of(router_calls("sglang", top_k=K + 3)), cover=cover)
    assert (p["status"], p["contract"]) == (
        "new_variant",
        "moe_block@1.0",
    )  # 4 routed a token, not the measured 2
    for g, top_k in ((group(*FMOE[:3]), None), (fmoe(K + 1), K + 5)):
        (p,) = assess(g, calls=calls_of(router_calls("sglang", top_k=top_k)), cover=cover)
        assert p["status"] == "needs_evidence" and "attr:topk" in p["missing"]
    # router calls at the MoE's rows that record top_k two ways: one routed count both fit, or none
    for values, status in (((K + 1, K), "add_rows"), ((K + 1, K + 5), "needs_evidence")):
        calls = {
            "select_experts": {
                T: [calls_of(router_calls("sglang", top_k=v))["select_experts"][T][0] for v in values]
            }
        }
        (p,) = assess(fmoe(K + 1), calls=calls, cover=cover)
        assert p["status"] == status


def test_the_problem_list_names_no_identifier_of_a_checkout_or_a_trace_and_its_refs_resolve(tmp_path):
    """problems.md tells a problem by its op's family, dims and dtypes and refers to contracts, variants, kernels,
    ops and call sites by stable neutral refs; problems.json keeps them whole, with a ref's identifier each."""
    word = "zz_sentinel"
    cover = checkout(tmp_path, lambda c: f"{word}_{c}", tag=f"{word}_")
    site = f"sglang/srt/models/{word}.py(9): forward"
    hot = {
        "decode": [
            {"name": f"{word}_experts", "op_class": "moe", "share_of_all": 0.3, "shapes": [group(*FMOE)]},
            {"name": f"{word}_gemm", "op_class": "gemm", "share_of_all": 0.2}
            | {"shapes": [group("aiter::gemm_a16w16", [[T, D], [R, D]], [BF16] * 2, site=site)]},
            {"name": f"{word}_op", "op_class": "other", "share_of_all": 0.1}
            | {"shapes": [group(f"{word}::op", [[T, D]], [BF16], site=site)]},
            {"name": f"{word}_launch", "op_class": "other", "share_of_all": 0.1}
            | {"shapes": [group(f"{word}::op", [[T, D]], [BF16], site=site) | {"op": None, "dims": None}]},
        ]
    }
    plist = problems.problems(hot, calls_of(router_calls("sglang")), cover)
    md, refs = problems.render([], plist), problems.references(plist)
    assert word not in md
    assert set(re.findall(problems.REF, md)) <= set(refs)
    assert {k[0] for k, v in refs.items() if word in v} >= set("CVKOS")  # contract, variant, kernel, op, site
    assert any(p["contract"] == f"{word}_moe_block@1.0" for p in plist)  # the JSON keeps them whole


def test_gemm_entry_points_are_read_by_their_signatures(tmp_path):
    """Each aiter GEMM entry point's arguments at their positions: an fp32 out is an out, not a scale; scales of one
    value a row are scales, not a bias; a preshuffled-B blockscale entry reads its activation scale column-major
    whatever its strides; an entry fusing an activation has no rule."""
    cover = checkout(tmp_path)
    fp32_out = group(
        "aiter::gemm_a16w16", [[T, D], [R, D]] + [[]] * 5 + [[T, R]], [BF16] * 2 + [""] * 5 + ["float"]
    )
    assert [(p["status"], p["facts"]["dtype:out"]) for p in assess(fp32_out, cover=cover)] == [
        ("new_variant", F32)
    ]
    per_row = group(
        "aiter::gemm_a8w8_bpreshuffle", [[T, D], [R, D], [T], [R]], ["c10::Float8_e4m3fn"] * 2 + ["float"] * 2
    )
    (p,) = assess(per_row, cover=cover)
    assert "dtype:b_scale" in p["facts"] and "dtype:bias" not in p["facts"]
    dims = [[T, D], [256, D], [T, 4], [2, 4]]
    contiguous = group(SCALED[0].removesuffix("_ck"), dims, SCALED[2][:4], [[D, 1], [D, 1], [4, 1], [4, 1]])
    assert [(p["status"], p["variant"]) for p in assess(contiguous, cover=cover)] == [
        ("covered", ["scaled_b_shuffled_n256"])
    ]
    fused = group("aiter::gemm_a16w16_activation", [[T, D], [R, D]], [BF16] * 2)
    assert [p["status"] for p in assess(fused, cover=cover)] == ["no_rule"]


# FMOE's strides, every operand packed
FMOE_STRIDES = [
    [D, 1],
    [D, 1],
    [G * D, D, 1],
    [D * I, I, 1],
    [1],
    [1],
    [1],
    [1],
    [],
    [4, 1],
    [8, 4, 1],
    [4, 1, 1],
]


def weights_calls(shuffled: bool | None, marks: bool = True) -> dict:
    """The recorded calls of the router, of its GEMM and of the experts; `marks`: tensors recorded with the
    attributes set on them (a shuffled weight says so there), None: the mark is not set."""

    def tensor(dims, dtype, mark=None):
        doc = {"shape": dims, "dtype": dtype, "stride": [math.prod(dims[i + 1 :]) for i in range(len(dims))]}
        return doc | ({"attrs": {} if mark is None else {"is_shuffled": mark}} if marks else {})

    def call(**args):
        return {T: [{"rows": T, "args": args, "_doc": "x"}]}

    (router,) = calls_of(router_calls("sglang"))["select_experts"][T]
    router["args"]["hidden_states"] = tensor([T, D], BF16)
    return {
        "select_experts": {T: [router]},
        problems.ROUTER_GEMM: call(hidden_states=tensor([T, D], BF16), weight=tensor([R, D], BF16)),
        problems.EXPERTS: call(
            x=tensor([T, D], BF16), w1=tensor([E, G, D], FP8, shuffled), w2=tensor([E, D, I], FP8, shuffled)
        ),
    }


def unverified(*groups, calls, cover) -> dict:
    (p,) = [p for p in assess(*groups, calls=calls, cover=cover) if p["family"] == "moe"]
    return p["unverified"] if p["status"] == "add_rows" else {"status": p["status"]}


def test_what_the_capture_shows_of_an_operand_is_not_left_to_confirm(tmp_path):
    """A MoE's operands are shown by the op's strides, the router's recorded input, its GEMM's launch and the recorded
    weights' marks. Strides alone never show a weight's layout: shuffling keeps them."""
    cover = checkout(tmp_path)
    packed = group(*FMOE[:3], FMOE_STRIDES, FMOE[4])
    bare = unverified(
        packed, calls=weights_calls(None, marks=False) | {problems.ROUTER_GEMM: {}}, cover=cover
    )
    weights = {"layout:router_weight": "plain", "layout:w1": "preshuffle", "layout:w2": "preshuffle"}
    assert bare == weights | {
        "dtype:router_weight": BF16,
        "layout:w2_scale": "plain",
    }  # a dim of 1 shows nothing
    router = group(*ROUTER, site="layers/moe/router.py")
    calls = weights_calls(None, marks=False) | {problems.ROUTER_GEMM: {}}
    assert "dtype:router_weight" not in unverified(packed, router, calls=calls, cover=cover)
    assert unverified(packed, calls=weights_calls(True), cover=cover) == {"layout:w2_scale": "plain"}


def test_a_weight_recorded_without_the_shuffled_mark_does_not_match_a_shuffled_schema(tmp_path):
    cover = checkout(tmp_path)
    packed = group(*FMOE[:3], FMOE_STRIDES, FMOE[4])
    assert unverified(packed, calls=weights_calls(None), cover=cover) == {"status": "new_variant"}


def test_an_operand_the_strides_show_transposed_is_not_taken_as_packed():
    assert problems.stored([4, 8], [8, 1]) == "row_major"
    assert problems.stored([4, 8], [1, 4]) == "column_major"
    assert problems.stored([3, 4, 8], [32, 8, 1]) == "row_major"
    assert problems.stored([3, 4, 8], [1, 3, 12]) is None
    assert problems.stored([1, 8], [8, 1]) is None and problems.stored([4, 8], None) is None


@pytest.mark.parametrize(
    "op, bias, attrs",
    [
        ("gemm_a16w16_asm", None, {"trans_b": True, "has_bias": False}),  # its bias argument was None
        ("gemm_a16w16_asm", [R], {"trans_b": True, "has_bias": True}),
        ("gemm_a8w8_blockscale_ck", None, {"trans_b": True, "has_bias": False, "scale_major_mode": "K"}),
    ],
)
def test_a_gemms_attrs_are_those_its_signature_and_arguments_fix(op, bias, attrs):
    if op.endswith("asm"):
        dims, types = [[T, D], [R, D], [T, R], bias or []], [BF16] * 3 + [BF16 if bias else ""]
    else:
        dims, types = [[T, D], [256, D], [T, 8], [2, 8], [T, 256]], [FP8] * 2 + ["float"] * 2 + [BF16]
    assert problems.gemm(group(f"aiter::{op}", dims, types), {})["attrs"] == attrs


def test_a_gemm_whose_bias_the_trace_does_not_type_leaves_it_to_confirm():
    g = group("aiter::gemm_a16w16_asm", [[T, D], [R, D], [T, R], []], [BF16] * 3)
    assert problems.gemm(g, {})["attrs"] == {"trans_b": True}


def test_a_norms_epsilon_is_the_one_every_launch_was_given(tmp_path):
    axes = {"n_tokens": None, "hidden_size": D}
    rows = ["n_tokens", "hidden_size"]
    inputs = {"input": (rows, BF16), "residual_in": (rows, BF16), "weight": (["hidden_size"], BF16)}
    outputs = {"out": (rows, BF16), "residual_out": (rows, BF16)}
    schema(tmp_path, "norm@1.0", "norm_add", axes, inputs, outputs, [({"n_tokens": 1}, True)])
    cover = coverage.schemas(tmp_path)

    def norm(m, *epsilon):
        concrete = [""] * 5 + list(epsilon)
        return group("aiter::add_rmsnorm", [[m, D]] * 4 + [[D], []], [BF16] * 5 + ["Scalar"], None, concrete)

    for launches, known in (
        ((norm(T, "1e-05"), norm(2 * T, "1e-05")), [1e-05]),
        ((norm(T, "1e-05"), norm(2 * T, "1e-06")), [1e-06, 1e-05]),  # two values: lanes takes neither
        ((norm(T, "1e-05"), norm(2 * T)), None),  # one launch does not say
    ):
        (p,) = assess(*launches, cover=cover)
        assert (p["status"], p["scalars"].get("epsilon")) == ("add_rows", known)

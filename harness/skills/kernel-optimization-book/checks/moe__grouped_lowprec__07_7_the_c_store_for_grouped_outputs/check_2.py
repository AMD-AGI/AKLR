"""The same cache-bit arms as check_1.py, each launch timed alone (moe/grouped_lowprec.md §7, lines 157, 167,
170, 176, 177; evidence E19, E21, E23, E24, E39). Read check_1.py's docstring for the statements and the arms.

check_1 times the whole op (sort, quant, stage 1, stage 2, reduction), which dilutes a store's effect in the
launches around it. Here the delivered kernel's call is run once at each place with its stage-1 and stage-2
launches captured (the module's `flydsl_moe_stage1` / `mxfp4_moe_gemm2` wrapped), and every arm replays one
launch on exactly those tensors with its own variant module's function: stage 2 (MXFP4 x MXFP8 down GEMM over
896 experts, route rows written as MXFP8 for the reduction) and stage 1 (gate/up GEMM + SiTUv2 + MXFP8 quant).
The ruler is kbcheck's: one launch in a CUDA graph, cache flushed before each call. Before timing, each stage-2
variant's output buffer is compared with the delivered one's byte for byte (s2_nostore excepted: an ablation).
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_1 import SHAPE, moe_task  # noqa: E402

META = {"order": "moe__grouped_lowprec__07_7_the_c_store_for_grouped_outputs", "page": "moe/grouped_lowprec.md",
        "statements": [157, 167, 170, 176, 177]}

HERE = os.path.dirname(os.path.abspath(__file__))
TOKENS = [1024, 2048, 4096, 9397, 16384, 32768]
S2 = ["s2_temporal", "s2_sc0", "s2_sc1", "s2_nt_sc1", "scale_nt", "s2_nostore"]


def capture(module, task, case):
    """The delivered call at ``case`` with the arguments of its stage-1 and stage-2 launches kept."""
    got = {}
    real1, real2 = module.flydsl_moe_stage1, module.mxfp4_moe_gemm2

    def stage1(*args, **kwargs):
        got["s1"] = (args, kwargs)
        return real1(*args, **kwargs)

    def stage2(*args, **kwargs):
        got["s2"] = (args, kwargs)
        return real2(*args, **kwargs)

    module.flydsl_moe_stage1, module.mxfp4_moe_gemm2 = stage1, stage2
    try:
        call = task.kernel_call(case)
        module.run(**call)
    finally:
        module.flydsl_moe_stage1, module.mxfp4_moe_gemm2 = real1, real2
    return call, got


def run():
    import torch

    task = moe_task(TOKENS)
    k = {n: kb.load_dir(os.path.join(HERE, n)) for n in ["moe_c_nt", "s1_temporal"] + S2}
    points, same = [], {}
    for case in task.cases:
        t = int(kb._case_axes(case)["n_tokens"])
        with kb.card():
            call, got = capture(k["moe_c_nt"], task, case)
            torch.cuda.synchronize()
        P = lambda launch, store: {"op": "fused_moe", "n_tokens": t, **SHAPE, "launch": launch, "store": store}
        a1, kw1 = got["s1"]
        arms1 = {n: (lambda m=k[n]: m.flydsl_moe_stage1(*a1, **kw1)) for n in ["moe_c_nt", "s1_temporal"]}
        arms1["moe_c_nt_again"] = arms1["moe_c_nt"]
        times = kb.time_arms(task, arms1)
        nt = times["moe_c_nt"]
        points.append(kb.point(P("stage 1", "control"), nt, times["moe_c_nt_again"],
                               labels=("delivered, nt C stores", "same kernel again"), control=True, line=170))
        points.append(kb.point(P("stage 1", "stage-1 C store, 8 B/lane fp8"), nt, times["s1_temporal"],
                               labels=("stage-1 C store nt", "stage-1 C store no cache bit"), claim="a", line=170))
        if "s2" not in got or got["s2"][1].get("out_dtype") != "fp8":
            continue  # n_tokens <= 1024: stage 2 is the bf16-atomic form, which the stage-2 variants do not change
        a2, kw2 = got["s2"]
        target = kw2["out"] if "out" in kw2 else None
        arms2 = {n: (lambda m=k[n]: m.mxfp4_moe_gemm2(*a2, **kw2)) for n in ["moe_c_nt"] + S2}
        arms2["moe_c_nt_again"] = arms2["moe_c_nt"]
        if target is not None:
            with kb.card():
                target.zero_()  # bytes no route writes (row pitch padding) must match too
                arms2["moe_c_nt"]()
                torch.cuda.synchronize()
                ref = target.clone()
                for n in S2[:-1]:
                    target.zero_()
                    arms2[n]()
                    torch.cuda.synchronize()
                    same[f"{t}:{n}"] = bool(torch.equal(target, ref))
                    assert same[f"{t}:{n}"], (case, n)
        times = kb.time_arms(task, arms2)
        nt = times["moe_c_nt"]
        ST = "stage-2 route C store, 16 B/lane fp8 whole rows"
        points.append(kb.point(P("stage 2", "control"), nt, times["moe_c_nt_again"],
                               labels=("delivered, nt C stores", "same kernel again"), control=True, line=170))
        points.append(kb.point(P("stage 2", ST), nt, times["s2_temporal"],
                               labels=("stage-2 C store nt", "stage-2 C store no cache bit"), claim="a", line=170))
        points.append(kb.point(P("stage 2", ST), times["s2_temporal"], times["s2_sc0"],
                               labels=("stage-2 C store no cache bit", "stage-2 C store sc0"), claim="a", line=167))
        points.append(kb.point(P("stage 2", ST), nt, times["s2_sc1"],
                               labels=("stage-2 C store nt", "stage-2 C store sc1"), claim="a", line=176))
        points.append(kb.point(P("stage 2", ST), nt, times["s2_nt_sc1"],
                               labels=("stage-2 C store nt", "stage-2 C store nt sc1"), claim="a", line=176))
        points.append(kb.point(P("stage 2", "stage-2 E8M0 scale store, 4 B/lane"), nt, times["scale_nt"],
                               labels=("E8M0 scale store no cache bit", "E8M0 scale store nt"), claim="a",
                               line=177))
        points.append(kb.point(P("stage 2", ST), times["s2_nostore"], nt,
                               labels=("stage-2 global stores deleted (ablation)", "stage-2 C store nt"),
                               claim="a", line=157))
    gaps = {f"{p['place']['n_tokens']}:{p['place']['launch']}:{p['labels'][1]}": round(p["gap_pct"], 2)
            for p in points}
    return {"points": points, "outputs_bit_identical": same,
            "finding": "per-launch gap of each one-bit variant (positive: b slower than a): " + str(gaps)}

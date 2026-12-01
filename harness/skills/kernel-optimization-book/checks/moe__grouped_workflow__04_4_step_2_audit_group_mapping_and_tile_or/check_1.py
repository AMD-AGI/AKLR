"""moe/grouped_workflow.md §4 "Step 2 — audit group mapping and tile order before the body", line 115 (unmarked):

  "What does a tile pay to find its group? Count the prologue instructions; a per-tile O(G) search is the usual
   culprit, and a lane-resident prefix table with a ballot count replaces it (grouped_group_mapping.md §5). ..."

The relation tested: replacing a per-tile O(G) search by a lane-resident prefix table + count (the ballot rule)
makes a grouped GEMM faster, and by how much along G (number of groups) and K (per-tile body length).
No grouped GEMM with a device-side lookup is delivered here (AKLR has no grouped GEMM op; the Turbo kernels are not
on this machine), so it is measured on the minimal Triton grouped GEMM grouped_lookup.py (beside this file, copied
from the check of grouped_group_mapping.md §5): bf16, M split per group, NT, 128x128x64 tiles, 8 warps; arms differ
only in the lookup. Ruler: kb.time_arms (graph timer, cache flushed), clock task from a GEMM template.
Axes: G 8 / 32 / 256 (one 64-lane chunk or several), K 2880 / 512 (long / short body), load balanced / skewed
(a quarter of the groups empty), one tile a program / persistent 256 programs.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "moe__grouped_workflow__04_4_step_2_audit_group_mapping_and_tile_or",
        "page": "moe/grouped_workflow.md", "statements": [115]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
M, N = 16384, 2880
PLACES = [(32, 2880, "balanced"), (8, 2880, "balanced"), (256, 2880, "balanced"), (8, 512, "balanced"),
          (32, 512, "skewed"), (256, 512, "skewed")]


def snr_db(out, ref):
    import torch
    err = (out.float() - ref).pow(2).sum()
    return float("inf") if err == 0 else float(10 * torch.log10(ref.pow(2).sum() / err))


def run():
    import torch
    import grouped_lookup as gl
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    names = {("vec", False): "lane-resident prefix count, 1 tile/program",
             ("scan", False): "per-tile O(G) scalar search, 1 tile/program",
             ("vec", True): "lane-resident prefix count, persistent 256",
             ("scan", True): "per-tile O(G) scalar search, persistent 256"}
    points, acc = [], {}
    for G, K, load in PLACES:
        prob = gl.Grouped(gl.lengths(G, M, load), N, K)
        ref = prob.reference().float()
        arms = {}
        for key, label in names.items():
            call, out = prob.arm(*key)
            out.zero_()
            call()
            torch.cuda.synchronize()
            s = snr_db(out, ref)
            acc[f"G={G},K={K},{load},{label}"] = round(s, 1)
            if s < 80:
                raise RuntimeError(f"{label} wrong at G={G} K={K} {load}: SNR {s:.1f} dB")
            arms[label] = call
        first = (G, K, load) == PLACES[0]
        if first:
            arms["lane-resident prefix count, 1 tile/program (again)"] = arms[names[("vec", False)]]
        t = kb.time_arms(task, arms, rounds=16)
        live = sum(-(-n // prob.BM) for n in gl.lengths(G, M, load)) * prob.nb
        base = {"op": "grouped_gemm", "G": G, "M": M, "N": N, "K": K, "load": load, "live_tiles": live,
                "k_steps_per_tile": K // 64}
        orig = (G == 32 and K == 2880)
        if first:
            points.append(kb.point({**base, "grid": "one tile a program"}, t[names[("vec", False)]],
                                   t["lane-resident prefix count, 1 tile/program (again)"],
                                   labels=(names[("vec", False)], "lane-resident prefix count, 1 tile/program (again)"),
                                   control=True, line=115))
        for pers, grid in ((False, "one tile a program"), (True, "persistent 256")):
            a, b = names[("vec", pers)], names[("scan", pers)]
            points.append(kb.point({**base, "grid": grid}, t[a], t[b], labels=(a, b), claim="a",
                                   original=orig, line=115))
        del prob, ref
        torch.cuda.empty_cache()
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "lane-resident lookup vs per-tile O(G) search on a Triton grouped GEMM, by G, K, load, grid"}

"""moe/grouped_workflow.md, section 7 "Usually dead", lines 182 and 185 (no evidence cited):

182: "BLOCK_N = 128 on an MXFP4 whole-loop NT body to cut N padding timed slower, though only on a build whose output
      was not yet correct; halving the N tile halves the reuse of each A tile."
185: "Occupancy-2 rebuilds of an MXFP4 grouped NT body (8 waves splitting the same 256x256 tile): splitting the tile
      halves each wave's MFMA stream. This does not make the opposite (1 wave per SIMD with AGPR accumulators) a
      rule; that move measured both ways."

The MXFP4 whole-loop NT body (a training fork) is not on this machine. The relations are general ones of a grouped NT
body, measured here on the bf16 grouped NT GEMM that is: aiter's persistent Triton gmm, one grouped launch.
  182: tile 256x256 against 256x128 (same K tile, waves, stages), at N where 256 pads (2880) and where it does not
       (4096), with groups that fill the CUs and groups that do not.
  185: the same 256x256 tile on 8 waves (aiter's tuned config) against 4 waves.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_workflow__07_7_usually_dead", "page": "moe/grouped_workflow.md", "statements": [182, 185]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
BASE = {"BLOCK_SIZE_M": 256, "BLOCK_SIZE_K": 64, "BLOCK_SIZE_N": 256, "GROUP_SIZE": 4, "GRID_DIM": 256,
        "num_warps": 8, "num_stages": 2, "waves_per_eu": 0, "matrix_instr_nonkdim": 16}
CONFIGS = {"256x256, 8 waves": BASE, "256x128, 8 waves": dict(BASE, BLOCK_SIZE_N=128),
           "256x256, 4 waves": dict(BASE, num_warps=4)}
# (rows per group, N, K)
PLACES = [([4096] * 8, 4096, 7168), ([4096] * 8, 2880, 7168), ([256] * 8, 2880, 7168), ([256] * 32, 4096, 7168),
          ([1024] * 8, 4096, 2048)]


def run():
    import math
    import torch
    from aiter.ops.triton.gemm.grouped.gmm import gmm

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 64}]))
    points, notes = [], []
    for index, (rows, n, k) in enumerate(PLACES):
        g, m = len(rows), sum(rows)
        gen = torch.Generator(device="cuda").manual_seed(0)
        w = torch.randn(g, n, k, device="cuda", dtype=torch.bfloat16, generator=gen) * 0.05
        a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        sizes = torch.tensor(rows, device="cuda", dtype=torch.int32)
        rhs = w.transpose(1, 2)
        outs = {label: torch.empty(m, n, device="cuda", dtype=torch.bfloat16) for label in CONFIGS}
        arms = {label: (lambda c=c, o=outs[label]: gmm(a, rhs, sizes, existing_out=o, config=c))
                for label, c in CONFIGS.items()}
        for fn in arms.values():
            fn()
        torch.cuda.synchronize()
        snrs = {}
        for label in CONFIGS:
            err = sig = 0.0
            for i in range(g):
                s, e = sum(rows[:i]), sum(rows[:i + 1])
                ref = a[s:e].float() @ w[i].float().t()
                err += float(((outs[label][s:e].float() - ref) ** 2).sum()); sig += float((ref ** 2).sum())
            snrs[label] = 10 * math.log10(sig / max(err, 1e-30))
        notes.append(f"{g}x{rows[0]} n={n} k={k}: SNR dB {snrs}")
        if min(snrs.values()) < 40:
            raise RuntimeError(f"wrong arm: {snrs}")
        chosen = dict(arms)
        if index == 0:
            chosen["256x256, 8 waves (again)"] = arms["256x256, 8 waves"]
        times = kb.time_arms(task, chosen, rounds=16)
        tiles256 = g * -(-rows[0] // 256) * -(-n // 256)
        place = {"op": "grouped_gemm_nt", "dtype": "bf16", "groups": g, "rows": f"{g}x{rows[0]}", "n": n, "k": k,
                 "tiles_256x256": tiles256, "tiles_256x128": g * -(-rows[0] // 256) * -(-n // 128)}
        points.append(kb.point(place, times["256x256, 8 waves"], times["256x128, 8 waves"],
                               labels=("tile 256x256 (BLOCK_N 256)", "tile 256x128 (BLOCK_N 128)"),
                               claim="a", line=182))
        points.append(kb.point(place, times["256x256, 8 waves"], times["256x256, 4 waves"],
                               labels=("256x256 tile on 8 waves", "256x256 tile on 4 waves"), claim=None, line=185))
        if index == 0:
            points.append(kb.point(place, times["256x256, 8 waves"], times["256x256, 8 waves (again)"],
                                   labels=("256x256 tile on 8 waves", "256x256 tile on 8 waves (same arm)"),
                                   control=True, line=182))
        del w, a, outs, arms, chosen
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "BLOCK_N 256 against 128 and 8 against 4 waves on one 256x256 tile, bf16 grouped NT gmm"}

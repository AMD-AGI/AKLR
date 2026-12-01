"""moe/grouped_group_mapping.md, section 3 "A static upper-bound grid, trimmed on the device", line 107 (unmarked):
"The dead share is at most `G / (ceil(M_total/BLOCK_M) + G)` of the M tiles, reached when every group is
BLOCK_M-aligned: 32 of 544 M blocks (5.9%) for 32 groups of 4096 rows at BLOCK_M = 256. With zero-row tiles that
share of workgroups runs the full K loop for nothing (dead quadrants likewise still issue their MFMAs)."

No grouped GEMM with group_offs is delivered on this machine (the kernels the section cites, Turbo FP8/MX/BF16, are
of another project), so the relation is measured on a minimal Triton grouped GEMM kept beside this check
(grouped_tt.py): the same kernel, grid (ceil(M_total/256)+G)*n_blocks, BM=256 BN=128 BK=64, with the dead
workgroups either leaving on `m_tile >= live` (arm a) or running as zero-row tiles over the full K loop (arm b).
The claim tested: arm b is slower, by about the dead share of workgroups."""
import os, sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch
import grouped_tt as gt

META = {"order": "moe__grouped_group_mapping__03_3_a_static_upper_bound_grid_trimmed_on_t",
        "page": "moe/grouped_group_mapping.md", "statements": [107]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
BM = 256

# (group sizes, N, K, original?)
PLACES = [
    ([4096] * 32, 2048, 2048, True),    # the page's example: 512 live + 32 dead M blocks
    ([4096] * 32, 2048, 512, False),    # short K loop
    ([4000] * 32, 2048, 2048, False),   # unaligned groups: 512 live of 532
    ([64] * 32, 2048, 4096, False),     # decode-like: one partial tile per group, 32 live of 40
    ([256] * 8, 2048, 4096, False),     # 128 live workgroups < 256 CUs, 128 dead
    ([512] * 8, 2048, 4096, False),     # 256 live workgroups = one per CU, 128 dead
]


def snr(o, r):
    e = (o.float() - r.float())
    return float(10 * torch.log10(r.float().pow(2).mean() / e.pow(2).mean().clamp_min(1e-30)))


def run():
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))  # only the clock
    points, notes = [], []
    for sizes, N, K, original in PLACES:
        ex, zr, outs, reference, live, bound, nb = gt.make(sizes, N, K, BM=BM)
        ex(); zr(); torch.cuda.synchronize()
        ref = reference()
        acc = {k: snr(o, ref) for k, o in outs.items()}
        assert min(acc.values()) > 40, acc      # bf16 output against torch per-group matmul
        del ref
        place = {"op": "grouped_gemm", "groups": len(sizes), "rows_per_group": sizes[0], "n": N, "k": K,
                 "block_m": BM, "live_m_tiles": live, "grid_m_tiles": bound, "n_blocks": nb,
                 "live_wgs": live * nb, "dead_share_pct": round(100 * (bound - live) / bound, 2)}
        arms = {"dead WGs exit on bid>=live": ex, "dead WGs zero-row full K loop": zr}
        if original:
            arms["dead WGs exit on bid>=live (control)"] = ex
        t = kb.time_arms(task, arms, rounds=16)
        points.append(kb.point(place, t["dead WGs exit on bid>=live"], t["dead WGs zero-row full K loop"],
                               labels=("dead WGs exit on bid>=live", "dead WGs zero-row full K loop"),
                               claim="a", original=original, line=107, snr_db=acc))
        if original:
            points.append(kb.point(place, t["dead WGs exit on bid>=live"], t["dead WGs exit on bid>=live (control)"],
                                   labels=("dead WGs exit on bid>=live", "dead WGs exit on bid>=live (control)"),
                                   control=True, line=107))
        notes.append(f"{len(sizes)}x{sizes[0]} N{N} K{K}: dead {bound-live}/{bound}, "
                     f"exit {kb.summary(t['dead WGs exit on bid>=live'])['median']:.1f}us "
                     f"zero-row {kb.summary(t['dead WGs zero-row full K loop'])['median']:.1f}us")
        del outs
        torch.cuda.empty_cache()
    return {"points": points, "finding": "; ".join(notes)}

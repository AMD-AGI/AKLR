"""moe/grouped_group_mapping.md, section 4 "Exit on the raw block id; remap over the live count".

line 120 (E1): "Remap over the grid bound and exit on the remapped id, and the dead ids all land on the last XCD, or on
  the last few once more than grid/8 ids are dead. ... 32 dead M blocks of 544 with 12 N blocks: XCDs 0-6 each ran 816
  tiles and XCD 7 ran 432, a makespan 816/768 = 6.25% over ideal. Fixing the order on MXFP4 grouped NT raised the score
  from 1.4292 to 1.4486 (+1.4%)."
line 126 (E15): "Remap over `live` but exit on the remapped id, and ids at or above `live` map into the live range:
  the ids below `live` already cover every tile once, so some tiles are computed twice and none is skipped."

The original kernel (Primus-Turbo MXFP4 grouped NT) is not on this machine. The relation is measured on a minimal
Triton M-split grouped GEMM (bf16, NT, BM = BN = 256, BK = 64, one tile per workgroup) whose arms differ only in the
order of exit and remap (grouped_order.py beside this file); the remap is FlyDSL MOE1's bijective XCD remap.
Per-XCD tile counts come from the arm's index arithmetic (bid % 8 is the XCD); per-tile execution counts from GPU
atomics in the kernel; times from kbcheck's graph ruler (a GEMM task supplies only the clock).
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__04_4_exit_on_the_raw_block_id_remap_over_th",
        "page": "moe/grouped_group_mapping.md", "statements": [120, 126]}

CLOCK = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SNR_MIN = 60.0  # bf16 output of an fp32 accumulation against a torch fp32 reference: 86 dB measured


def skewed(G, M, seed):
    import random
    rng = random.Random(seed)
    w = [rng.paretovariate(1.5) for _ in range(G)]
    lens = [int(M * x / sum(w)) for x in w]
    lens[0] += M - sum(lens)
    return lens


# (name, group lengths, N, K, claim at line 120: the arm the statement predicts faster, original?)
PLACES = [
    ("G32 x 4096 aligned", [4096] * 32, 2944, 2944, "a", True),       # E1: 544 M blocks, 32 dead, 12 N blocks
    ("G32 skewed, unaligned", skewed(32, 131072, 1), 2944, 2944, "a", False),
    ("G8 x 16384 aligned", [16384] * 8, 2944, 2944, "tie", False),    # 8 dead of 520: 780/768 = +1.6% predicted
    ("G32 x 512 aligned", [512] * 32, 2944, 2944, "a", False),        # 32 dead of 96 > grid/8: last 3 XCDs
    ("G8 x 1024 aligned", [1024] * 8, 2944, 2944, None, False),       # 480 workgroups: under two per CU
    ("G32 x 4096 aligned, K 768", [4096] * 32, 2944, 768, "a", False),  # short K loop per tile
]


def run():
    import torch
    import grouped_order as go

    task = kb.Task(kb.schema_text(CLOCK, workloads=[{"m": 1}]))
    points, notes = [], []
    for name, lens, N, K, claim, original in PLACES:
        p = go.Problem(lens, N, K)
        dead = p.grid - p.live
        place = {"op": "grouped_gemm_nt", "G": p.G, "M_total": p.M, "N": N, "K": K, "BM": 256, "BN": 256,
                 "lens": name, "grid": p.grid, "live": p.live, "dead_ids": dead}
        ref = p.reference()
        for order in (0, 1, 2):
            p.C.zero_()
            snr = go.snr_db(p.launch(order), ref)
            assert snr >= SNR_MIN, (name, order, snr)
        per1 = go.simulate_xcd_tiles(p.live, p.grid, 1)
        per0 = go.simulate_xcd_tiles(p.live, p.grid, 0)
        points.append(kb.value(dict(place), [max(per1) / (p.live / 8)], what="makespan over ideal, remap over grid then"
                               " exit on remapped id (max live tiles per XCD / (live/8))", unit="ratio",
                               claimed=(max(per1) / (p.live / 8)) if original else None, original=original, line=120,
                               per_xcd_remap_grid=per1, per_xcd_exit_raw=per0))
        c2 = p.tile_counts(2)
        c0 = p.tile_counts(0)
        c1 = p.tile_counts(1)
        points.append(kb.value(dict(place), [float((c2 == 2).sum().item())], what="tiles computed twice, remap over"
                               " live then exit on remapped id", unit="tiles", original=False, line=126,
                               skipped=int((c2 == 0).sum().item()), max_runs=int(c2.max().item()),
                               dup_exit_raw=int((c0 != 1).sum().item()), dup_remap_grid=int((c1 != 1).sum().item())))
        arms = {"exit raw bid, remap over live": lambda: p.launch(0),
                "remap over grid, exit remapped": lambda: p.launch(1),
                "remap over live, exit remapped": lambda: p.launch(2)}
        if original:
            arms["exit raw bid, remap over live (2nd label)"] = lambda: p.launch(0)
        t = kb.time_arms(task, arms, rounds=16)
        a = t["exit raw bid, remap over live"]
        points.append(kb.point(dict(place), a, t["remap over grid, exit remapped"],
                               labels=("exit raw bid, remap over live", "remap over grid, exit remapped"),
                               claim=claim, original=original, line=120))
        points.append(kb.point(dict(place), a, t["remap over live, exit remapped"],
                               labels=("exit raw bid, remap over live", "remap over live, exit remapped"),
                               claim=None, original=False, line=126))
        if original:
            points.append(kb.point(dict(place), a, t["exit raw bid, remap over live (2nd label)"],
                                   labels=("exit raw bid, remap over live", "same arm, 2nd label"), control=True,
                                   line=120))
        del p, ref
        torch.cuda.empty_cache()
    return {"points": points, "finding": "the order of exit and remap: per-XCD tile split, duplicated tiles and time "
                                         "on a Triton grouped GEMM at six places"}

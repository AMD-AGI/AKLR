"""moe/grouped_tile_pricing.md section 4, lines 117, 119, 123, 149 (first sentence), 154: the general relations,
measured on a FlyDSL bf16 GEMM here (Turbo's grouped MXFP8/MXFP4/fp8 kernels of E16-E28 are not on this machine).

117: "When OUT % BLOCK != 0 and OUT % BLOCK <= BLOCK / 2, the back half of the last block is padding: its quadrants'
     MFMAs and LDS reads are dead. Pick the variant with a scalar branch on readfirstlane(block == last)."
119: "Start by deleting only ds_read + MFMA and keep every g2s, s_barrier and vmcnt identical ... (E16) +1.3-4.1%
     measured against 6.25-8.16% of the MFMAs on paper (about half)"
123: "Count on 20-50% of the MFMAs saved. (E17)"
149: "The two M halves of a tile sit on different waves. Idling wave_m == 1 does not shorten the tile" (here the N
     halves: the same relation along the other axis)
154: "Is the boundary tile on the makespan? A cheap boundary tile that finishes early, off the makespan, saves
     nothing ... Measure at the deployed depth."

Arms, both from halfn/kernel.py (p3A's builder, /shared/ab_kernels/p3A, with a HALF knob added): the full body on
every tile, and the same kernel whose last N block (n % BN = BN / 2) takes, by a readfirstlane scalar branch, a body
without the dead columns' ds_reads and MFMAs; every DMA, barrier, wait count and store kept. Two layouts:
  cols : 128x96 tiles, 4 waves stacked in M, every wave spans all 96 columns: the dead half is 3 of each wave's
         6 fragment columns (each wave of the boundary tile gets shorter);
  cols256: the same with 256x96 tiles (64x96 a wave: twice the MFMAs per byte loaded);
  waves: 128x192 tiles, 2x2 waves: the dead half is the two waves of N column 1 (they idle, the others do not).
MFMAs deleted on paper: 0.5 / N_BLOCKS of the GEMM's. One workgroup per CU (LDS), one tile per workgroup, so the
axis that decides is the dispatch depth tiles / 256.
"""
import sys; sys.path.insert(0, "/exp")
import functools
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__04_4_boundary_half_tiles_what_to_delete_wha",
        "page": "moe/grouped_tile_pricing.md", "statements": [117, 119, 123, 149, 154]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
# (layout, n, k, [m ...]); BN 96 for cols / cols256, 192 for waves; every n leaves the last block half padding
PLACES = [
    ("cols", 144, 1024, [8192, 65536, 262144]), # 2 blocks: 25% of the MFMAs on paper; 0.5, 4 and 16 rounds
    ("cols", 144, 4096, [65536]),               # the same at 4x the K steps per tile
    ("cols", 336, 1024, [8192, 32768, 131072]), # 4 blocks: 12.5%; 1, 4, 16 rounds
    ("cols256", 144, 4096, [16384, 131072]),    # 256x96 tiles (64x96 a wave): 25%; 0.5 and 4 rounds
    ("waves", 480, 1024, [8192, 32768]),        # 3 blocks: 16.7%; 0.75, 3 rounds
]
BN = {"cols": 96, "cols256": 96, "waves": 192}
BM = {"cols": 128, "cols256": 256, "waves": 128}


def run():
    points = []
    mod = kb.load_dir(HERE / "halfn")
    notes = []
    control_done = False
    for layout, n, K, ms in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": K}, workloads=[{"m": m} for m in ms]))
        full = functools.partial(mod.run, layout=layout, half=0)
        half = functools.partial(mod.run, layout=layout, half=1)
        nb = -(-n // BN[layout])
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            tiles = -(-m // BM[layout]) * nb
            acc = {name: kb.accuracy(task, fn, case) for name, fn in (("full", full), ("half", half))}
            snr = {name: min(v.get("snr_db", float("-inf")) for v in r.values()) for name, r in acc.items()}
            notes.append(f"{layout} n={n} m={m}: SNR full {snr['full']:.1f} dB, half-N body {snr['half']:.1f} dB")
            if not snr["half"] >= min(snr["full"], 60.0) - 1.0:
                raise RuntimeError(f"half-N body wrong at {layout} n={n} m={m}: {acc}")
            arms = {"full body": full, "half-N body": half}
            if not control_done:
                arms["full body (control)"] = full
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": n, "k": K, "m": m, "layout": layout,
                     "tiles": tiles, "rounds": round(tiles / 256, 3), "mfma_deleted_pct": round(50.0 / nb, 2)}
            if not control_done:
                points.append(kb.point(place, t["full body"], t["full body (control)"],
                                       labels=("full body", "full body (control)"), control=True, line=119))
                control_done = True
            deep = tiles > 256
            if layout != "waves":
                labels = ("half-N body (dead columns' ds_read+MFMA deleted)", "full body")
                points.append(kb.point(place, t["half-N body"], t["full body"], labels=labels,
                                       claim="a" if deep else "tie", line=119 if deep else 154))
                ret = kb._at_case([100.0 * 100.0 * (f / h - 1.0) / (50.0 / nb)
                                   for f, h in zip(t["full body"], t["half-N body"])], case)
                points.append(kb.value(place, ret, what="% of the on-paper MFMA saving returned as time", unit="%",
                                       line=123))
            else:
                labels = ("half-N body (dead waves idle)", "full body")
                points.append(kb.point(place, t["half-N body"], t["full body"], labels=labels, claim="tie",
                                       line=149))
    return {"points": points, "notes": notes,
            "finding": "deleting the dead half's ds_reads and MFMAs pays only past one dispatch round, and only "
                       "when the dead columns are spread over every wave; see the points"}

"""gemm/grid_pricing.md, section 1, line 119 (evidence E4; E5 not reproduced here):

  "(E4) A ragged last round can flip the XCD order: grouping won ~7% with a near-full last round and lost 2-6% at
   2% more M (12-tile last round); running those rows as a second small-tile launch kept the grouped head (~4% net).
   (E5) On another kernel that head + tail pair lost ~4% to one launch of shorter tiles filling the last round:
   race both."

E4's kernel (a tuning run's bf16 N=7168 K=1536 GEMM with XCD group sizes) is not on this machine. The relation is
measured on aiter's FlyDSL HGEMM (flydsl_hgemm), whose `group_m` is an XCD grouping of the same kind: workgroup
ids are dealt to the 8 XCDs, each XCD's run of ids walks `group_m`-row groups of tiles column by column; group_m=0
is plain row-major. Its swizzle only engages when the tile count is a multiple of 8, so with 256x256 tiles on N=7168
(28 tile columns) M must cover an even number of 256-row blocks: m=9397 (37 blocks) cannot be read with it. The
places are therefore a near-full last round (m=9216: 1008 tiles, last round 240 of 256, E4's place) and ragged ones
(m=9728: 1064 tiles, last 40; m=10240: 1120, last 96; m=8704: 952, last 184), at E4's K=1536 and at K=7168.
256x256x64 tiles, 8 waves, 2 stages: 128 KiB LDS, one workgroup per CU.
"""
import sys; sys.path.insert(0, "/exp")
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import common as c

META = {"order": "gemm__grid_pricing__01_1_count_workgroups_and_dispatch_rounds_b", "page": "gemm/grid_pricing.md",
        "statements": [119]}
BASE = dict(block_m=256, block_n=256, block_k=64, stages=2, split_k=1, m_waves=2, n_waves=4, k_waves=1, group_m=0,
            policy="ft")
PLACES = [(7168, 1536, 9216, True), (7168, 1536, 9728, False), (7168, 1536, 10240, False),
          (7168, 1536, 8704, False), (7168, 7168, 9216, False), (7168, 7168, 9728, False)]


def run():
    points, notes = [], []
    for n, k, m, original in PLACES:
        tiles = c.grid(BASE, m, n)
        last = tiles - (tiles - 1) // 256 * 256
        arms = {f"row-major, no XCD grouping ({tiles} WG)": BASE,
                f"XCD grouping group_m 3 ({tiles} WG)": dict(BASE, group_m=3),
                f"XCD grouping group_m 8 ({tiles} WG)": dict(BASE, group_m=8)}
        times, snr = c.race(n, k, m, arms)
        labels = list(arms)
        place = {"op": "gemm", "m": m, "n": n, "k": k, "last_round_wg": last}
        claim = "a" if last >= 224 else "b"   # grouping wins with a near-full last round, loses with a ragged one
        for g in labels[1:]:
            p = kb.point(place, times[g], times[labels[0]], labels=(g, labels[0]), claim=claim, original=original,
                         line=119, snr_db=snr)
            points.append(p)
            notes.append(f"m{m} k{k} last {last}: {g.split(' (')[0]} {p['ratio']:.3f}")
        if original:
            points.append(kb.point(place, times[labels[0]], times[labels[0]], labels=(labels[0], labels[0] + " (again)"),
                                   control=True, line=119))
    return {"points": points, "finding": "ratio = row-major time / grouped time: " + "; ".join(notes)}

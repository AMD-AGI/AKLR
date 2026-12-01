"""gemm/wait_free_fold.md, section Counter-signals, line 193 (E1, E21, E22):
"A fold that waits is faster where its work spreads over all splits: the owner-per-slice spin fold beat this one by
15.6% at m=128 (8 splits, one workgroup now reads 7 planes) and by 22% at m=256 on a larger tile (E1). ... A fold
that waits is safe when each wait is bounded and a split that runs out hands its share on ...: a bf16 GEMM with
N 3648 x K 7168 (two fold variants, one at m 40 and 48, the other at m 80-240) ..."

The spin fold of E1 is not delivered. The relation "a fold whose splits wait and each sum a share of the tile beats a
wait-free fold in which one split reads the other planes" is measured on the delivered N 3648 x K 7168 kernel
(gemm_n3648_k7168/df3ce7632a470864), whose builder has both: FOLD 4 / 5 the bounded-wait share fold (fp32 / 24-bit
partials), FOLD 1 / 2 a wait-free exchange-arrival tree (the second of each pair to arrive climbs; the root reads
the other planes). n3648_foldswap/ is the delivered source with every split-K row's FOLD swapped 1<->4, 2<->5,
nothing else changed. Every row runs S = 4 splits on 228 (m 24-240) workgroups, one per CU.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__04_counter_signals", "page": "gemm/wait_free_fold.md", "statements": [193]}
HERE = Path(__file__).resolve().parent
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3648_k7168/df3ce7632a470864.json"
MS = [24, 32, 40, 48, 56, 64, 80, 120, 160, 240]
SHARE_FOLD = {40, 48, 80, 96, 112, 120, 160, 200, 240}  # rows the delivered table runs with FOLD 4 / 5
SHARE = "bounded-wait share fold, every split sums 1/4 of the tile"
TREE = "wait-free exchange-arrival tree, root split reads the other planes"


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(DELIVERED, workloads=[{"m": m} for m in MS]))
    delivered = kb.load_impl(DELIVERED)
    swapped = kb.load_dir(HERE / "n3648_foldswap")
    for case in task.cases:
        m = int(case.split("=")[1])
        print(f"check_2: m={m} accuracy", file=sys.stderr, flush=True)
        share, tree = (delivered, swapped) if m in SHARE_FOLD else (swapped, delivered)
        ref = kb.accuracy(task, delivered.run, case)["out"]
        acc = kb.accuracy(task, swapped.run, case)["out"]
        notes.append(f"m{m} delivered snr {ref['snr_db']:.1f} dB, swapped {acc.get('snr_db')}")
        if not (acc.get("nonfinite_match") and acc.get("snr_db", 0) >= ref["snr_db"] - 1.0):
            notes.append(f"m{m}: swapped arm fails the bound, not timed")
            continue
        arms = {"share": share.run, "tree": tree.run}
        if m == 80:
            arms["share2"] = share.run
        print(f"check_2: m={m} timing", file=sys.stderr, flush=True)
        times = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 3648, "k": 7168, "m": m, "splits": 4,
                 "delivered_fold": "share" if m in SHARE_FOLD else "tree"}
        points.append(kb.point(place, times["share"], times["tree"], labels=(SHARE, TREE), claim="a"))
        if "share2" in times:
            points.append(kb.point(dict(place, control=1), times["share"], times["share2"],
                                   labels=(SHARE, SHARE + " (again)"), control=True))
    return {"points": points, "notes": notes,
            "finding": "bounded-wait share fold vs wait-free tree on the delivered N3648 K7168 kernel per m"}

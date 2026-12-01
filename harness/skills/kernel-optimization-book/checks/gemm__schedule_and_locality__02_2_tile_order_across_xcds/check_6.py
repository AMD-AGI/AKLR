"""gemm/schedule_and_locality.md §2, line 91 (E3, E4; E34's kernel is not delivered):

"Split-K: race giving each XCD a contiguous run of one split's tiles against all splits of a few tiles. (E3, E4) On
one kernel it was 46.5 -> 37.8 us on a split-4 grid at M = 893, and the tile-major run was 11% slower there and 2%
slower at M = 500. ... race the order with the fold you ship."

The kernel of E3/E4 is delivered: gemm_n2112_k7168/8fccc9b8902f6794 (bf16, N 2112 x K 7168; m 113-960: 192x192 tiles,
2x4 waves, 3 stages, split 4, distributed fold: every split reduces a quarter of the tile after the others arrived).
Its order is split-major (each XCD a contiguous run of one split's tiles). Two one-line variants of its order, kept
beside this check: tile-major (each XCD a contiguous run of whole tiles, a tile's 4 splits adjacent) and no remap
(the (tile, split) pairs in split-major order dealt round-robin over the XCDs).
Places: m = 893 and 500 (the evidence), 128, 256, 960 (the end of the split-4 range).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__02_2_tile_order_across_xcds", "page": "gemm/schedule_and_locality.md",
        "statements": [91]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2112_k7168/8fccc9b8902f6794.json"
SM = "split 4, distributed fold, split-major XCD runs (delivered)"
TM = "split 4, distributed fold, tile-major XCD runs"
RR = "split 4, distributed fold, no remap (round-robin)"


def run():
    kernels = {SM: kb.load_impl(GEMM).run, TM: kb.load_dir(HERE / "splitk_tile_major").run,
               RR: kb.load_dir(HERE / "splitk_round_robin").run}
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 2112, "k": 7168},
                                  workloads=[{"m": m} for m in (128, 256, 500, 893, 960)]))
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        for name, fn in kernels.items():
            acc = kb.accuracy(task, fn, case)["out"]
            assert acc["snr_db"] > 40.0, (case, name, acc)
            notes.append(f"m={m} {name}: SNR {acc['snr_db']:.1f} dB")
        arms = dict(kernels)
        if m == 893:
            arms[SM + " again"] = kernels[SM]
        t = kb.time_kernels(task, case, arms, baseline=True)
        tiles = -(-m // 192) * 11
        place = {"op": "gemm", "n": 2112, "k": 7168, "m": m, "dtype": "bf16", "tile": "192x192", "split_k": 4,
                 "workgroups": tiles * 4, "kernel": "flydsl 8fccc9b8902f6794"}
        orig = m in (500, 893)
        points.append(kb.point(place, t[SM], t[TM], labels=(SM, TM), claim="a" if orig else None, original=orig,
                               line=91))
        points.append(kb.point(place, t[SM], t[RR], labels=(SM, RR), claim="a" if m == 893 else None,
                               original=m == 893, line=91))
        points.append(kb.point(place, t[SM], t["baseline"], labels=(SM, "aiter baseline"), line=91))
        if m == 893:
            points.append(kb.point(place, t[SM], t[SM + " again"], labels=(SM, SM + " again"), control=True, line=91))
    return {"points": points, "notes": notes,
            "finding": "split-major against tile-major and round-robin (tile, split) orders with the distributed fold "
                       "of the delivered N 2112 x K 7168 kernel (see points)"}

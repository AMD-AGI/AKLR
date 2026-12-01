"""patterns/low_cu_utilization.md, "Rule out first", line 38 (E3):
"An idle-device ruler. A single-shape tuner on an idle GPU overvalues split-K when the real step keeps the CUs
the split would borrow busy with concurrent work (S15) (field, E3), and it has also undervalued a tail split by
letting the under-filled arm boost its clock (S16); measure CU-fill levers under the real load mix."

E3: split-K 2 against split-K 1 on a 128-tile grid (128x4096x8192, 64x8192x2048): 47.6% and 40.8% less time idle,
0.1-0.4% slower with a kernel on a second stream holding the other 128 CUs (hand-written HIP GEMM, not here).

Arms: the MFMA tile path of the delivered gemm_n6144_k16384 FlyDSL kernel (splitk/kernel.py, its builder's
split_k knob), on a 128-tile grid at both E3 shapes. Only the idle half of E3 is measured: a
load built here (hog/hog.py, 64 or 128 workgroups spinning a set 60 us of s_memrealtime on a side stream in the
same call) read 104-195 us alone on AKLR's graph timer and made (GEMM + spin) - (spin alone) negative in some
rounds, so this ruler cannot give a kernel's time beside concurrent work; hog/ is kept for whoever builds one.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "patterns__low_cu_utilization__02_rule_out_first", "page": "patterns/low_cu_utilization.md",
        "statements": [38]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
# (m, n, k) -> (tile_m, tile_n, m_warps, n_warps, stages): 128 tiles each
PLACES = {(128, 4096, 8192): (128, 32, 2, 2, 4), (64, 8192, 2048): (64, 64, 2, 2, 6)}


def arm(n, k, tile, split):
    mod = kb.load_dir(HERE / "splitk")
    bm, bn, wm, wn, st = tile
    mod.configure(n, k, (bm, bn, wm, wn, st, split, 1))
    return mod


def run():
    points, notes = [], []
    for (m0, n, k), tile in PLACES.items():
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m0}]))
        case = task.cases[0]
        m = int(kb._case_axes(case)["m"])
        call = task.kernel_call(case)
        s1, s2 = arm(n, k, tile, 1), arm(n, k, tile, 2)
        for label, mod in (("split1", s1), ("split2", s2)):
            notes.append(f"{case},n={n},k={k} {label}: {kb.accuracy(task, mod.run, case)}")
        arms = {"split-K 1 (128 wg)": lambda: s1.run(**call),
                "split-K 2 (256 wg)": lambda: s2.run(**call),
                "control: split-K 1 (128 wg), again": lambda: s1.run(**call)}
        t = {label: kb._at_case(v, case) for label, v in kb.time_arms(task, arms).items()}
        place = {"op": "gemm", "m": m, "n": n, "k": k, "tiles": 128, "load": "idle device"}
        points.append(kb.point(place, t["split-K 1 (128 wg)"], t["split-K 2 (256 wg)"],
                               labels=("split-K 1 (128 wg)", "split-K 2 (256 wg)"), claim="b", original=True,
                               line=38))
        points.append(kb.point(place, t["split-K 1 (128 wg)"], t["control: split-K 1 (128 wg), again"],
                               labels=("split-K 1 (128 wg)", "control: split-K 1 again"), control=True, line=38))
    return {"points": points, "notes": notes,
            "finding": "split-K 2 vs 1 on a 128-tile grid on an idle device (the loaded half is not measurable on this ruler)"}

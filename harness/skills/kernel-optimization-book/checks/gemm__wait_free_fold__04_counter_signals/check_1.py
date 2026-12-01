"""gemm/wait_free_fold.md, section Counter-signals.

Line 214 (E7): "A separate fold launch can still win: on a bf16 GEMM with N = K = 6144 at m=128 (split 4, 96 columns
per workgroup), the launch-tagged counter fold read 24.66 us against 23.87 for the fold launch ..." (E7 also: the
counter fold won at m=64, 18.30 vs 19.38).

Line 193 (E18 part): "At m=128, split 4 on 128x96 tiles (still 256 workgroups) read 43.3 us against 47.6 for the final
kernel's split 8".

The N = K = 6144 counter-fold kernel of E7 is not delivered (the delivered gemm_n6144_k6144 keeps only the fold
launch), so the relation "in-kernel last-arriver counter fold vs the same GEMM with the fold in a second launch" is
measured on the delivered counter-fold kernel gemm_n6144_k16384/bcdd859c59f09017 and copies of it:
  ctr_*  the delivered source (shape constants set; an m <= 256 row equal to its m <= 128 row added)
  fl_*   the same main loop and packed partials, no counter: every split stores and exits, a second launch of
         TILES*WAVES one-wave workgroups folds the planes in split order
  s4_*   the delivered source with the m <= 128 row at split 4 on 128x96 tiles (was split 8 on 128x192)
  fls4_* fl_* with that same m <= 128 row: split 4, 96 columns per workgroup at m 65-128, the configuration of E7
At N 6144 / K 16384, m <= 128 the delivered JSON itself is the counter arm.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__04_counter_signals", "page": "gemm/wait_free_fold.md", "statements": [193, 214]}
HERE = Path(__file__).resolve().parent
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"

# (n, k) -> m values
PLACES = {(6144, 16384): [32, 64, 96, 128, 256], (6144, 4096): [64, 128, 256], (3072, 8192): [64, 128]}

CTR = "counter fold, last arriver folds in kernel"
FL = "fold in a second launch, no counter"
S8 = "split 8 on 128x192 tiles (delivered), counter fold"
S4 = "split 4 on 128x96 tiles, counter fold"


def run():
    points, notes = [], []
    delivered = kb.load_impl(DELIVERED)
    for (n, k), ms in PLACES.items():
        task = kb.Task(kb.schema_text(DELIVERED, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        ctr_dir = kb.load_dir(HERE / f"ctr_n{n}_k{k}")
        fl = kb.load_dir(HERE / f"fl_n{n}_k{k}")
        s4 = kb.load_dir(HERE / f"s4_n{n}_k{k}")
        fls4 = kb.load_dir(HERE / f"fls4_n{n}_k{k}")
        for case in task.cases:
            m = int(case.split("=")[1])
            ctr = delivered if (n, k) == (6144, 16384) and m <= 128 else ctr_dir
            arms = {"ctr": ctr.run, "fl": fl.run}
            if 64 < m <= 128:
                arms["s4"] = s4.run
                arms["fls4"] = fls4.run
            if (n, k, m) == (6144, 16384, 64):
                arms["ctr2"] = ctr_dir.run  # same code as the delivered at m <= 128: the control
            # accuracy bound: the counter arm's own SNR at this case, less 1 dB, and matching non-finites
            ref = kb.accuracy(task, ctr.run, case)["out"]
            ok = {}
            for label, fn in arms.items():
                acc = kb.accuracy(task, fn, case)["out"]
                ok[label] = acc.get("nonfinite_match") and acc.get("snr_db", 0) >= ref["snr_db"] - 1.0
                notes.append(f"n{n} k{k} m{m} {label} snr {acc.get('snr_db'):.1f} dB (bound {ref['snr_db'] - 1:.1f})")
            arms = {l: f for l, f in arms.items() if ok[l]}
            times = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            if "fl" in times and "ctr" in times:
                claim = "a" if m >= 128 else ("b" if m <= 64 else None)
                points.append(kb.point(dict(place, statement=214), times["fl"], times["ctr"], labels=(FL, CTR),
                                       claim=claim, original=False))
            if "s4" in times and "ctr" in times:
                points.append(kb.point(dict(place, statement=193), times["s4"], times["ctr"], labels=(S4, S8),
                                       claim="a", original=(n, k, m) == (6144, 16384, 128)))
            if "s4" in times and "fls4" in times:
                points.append(kb.point(dict(place, statement=214, split=4, tile="128x96"), times["fls4"], times["s4"],
                                       labels=(FL + ", split 4 on 128x96", CTR + ", split 4 on 128x96"),
                                       claim="a" if m >= 128 else None))
            if "ctr2" in times:
                points.append(kb.point(dict(place, statement="control"), times["ctr"], times["ctr2"],
                                       labels=(CTR + " (delivered json)", CTR + " (check copy)"), control=True))
    return {"points": points, "notes": notes,
            "finding": "fold placement and split depth of the delivered N6144 K16384 counter-fold kernel, per m, K, N"}

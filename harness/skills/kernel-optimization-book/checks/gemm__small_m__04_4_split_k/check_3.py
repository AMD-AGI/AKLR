"""gemm/small_m.md § 4. Split-K, lines 156 and 157 (the reduction's fixed cost).

156: "The reduction is a fixed cost: about a third to a half of an M=1 call on one kernel (E33)."
157: "In the generic kernel, split 0 writes zero (or the bias) into C and raises a per-tile signal, the other splits
spin until it is visible, and every split adds its bf16-rounded partial into C with an atomicrmw fadd ... That
protocol cost 1.5-2.5 us per launch at M=1" (E33: 2048x2048, M=1, split-K 8 4.657 -> 2.194 us, split-K 4 4.180 ->
2.664 us with a timing-only plain store in place of zero-C + spin + atomics; graph, hot weight).

Arms: aiter's FlyDSL A16W16 'ft' kernel (whose split-K is exactly that protocol: split 0 zeroes C or writes the
bias, publishes a launch-tagged signal, the others spin on it, all add bf16 partials with packed atomics), and a
timing-only copy of it under nowait/ with the zeroing, ticket, signal, spin and atomics removed (plain stores).
The copy is checked bitwise at split-K 1; at split-K > 1 its output is wrong by design, as E33's arm was.
This ruler flushes the cache before every call (the weight read from HBM), where E33 replayed a warm weight.
"""
import os
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kbcheck as kb
import arms

META = {"order": "gemm__small_m__04_4_split_k", "page": "gemm/small_m.md", "statements": [156, 157]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (n, k, m, tile (bm, bn, bk, mw, nw), split, original)
PLACES = [
    (2048, 2048, 1, (16, 32, 64, 1, 2), 8, True),
    (2048, 2048, 1, (16, 32, 64, 1, 2), 4, True),
    (2048, 2048, 16, (16, 32, 64, 1, 2), 8, False),
    (2048, 2048, 64, (64, 32, 64, 2, 2), 4, False),
    (32, 6144, 1, (16, 32, 64, 1, 2), 12, False),
    (16384, 2048, 1, (16, 32, 64, 1, 2), 2, False),
    (2048, 7168, 1, (16, 32, 64, 1, 2), 4, False),
]


def run():
    nowait = kb.load_dir(os.path.join(HERE, "nowait"))
    points, notes = [], []
    control = False
    for n, k, m, tile, s, original in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        bm, bn, bk, mw, nw = tile
        real, stripped = arms.hgemm(bm, bn, bk, s, mw, nw), nowait.hgemm_nowait(bm, bn, bk, s, mw, nw)
        whole = arms.hgemm(bm, bn, bk, 1, mw, nw)
        acc_real = kb.accuracy(task, real, case)["out"]
        acc_nw1 = kb.accuracy(task, nowait.hgemm_nowait(bm, bn, bk, 1, mw, nw), case)["out"]
        acc_whole = kb.accuracy(task, whole, case)["out"]
        notes.append(f"n={n} k={k} m={m}: split-K {s} snr {acc_real['snr_db']:.1f} dB, split-K 1 "
                     f"{acc_whole['snr_db']:.1f}, protocol-free copy at split-K 1 {acc_nw1['snr_db']:.1f} "
                     f"(max diff {acc_nw1['max_abs_diff']} against aiter's split-K 1 {acc_whole['max_abs_diff']})")
        if acc_real["snr_db"] < 40 or acc_nw1["max_abs_diff"] != acc_whole["max_abs_diff"]:
            continue
        la, lb = f"split-K {s}, no zeroing/spin/atomics (timing only)", f"split-K {s}, zero C + spin + bf16 atomics"
        lw = "no K split"
        arms_ = {la: stripped, lb: real, lw: whole}
        if not control:
            arms_[lb + " (again)"] = real
        times = kb.time_kernels(task, case, arms_)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "split_k": s, "tile": f"{bm}x{bn}"}
        points.append(kb.point(place, times[la], times[lb], labels=(la, lb), claim="a", original=original, line=157))
        cost = [b - a for a, b in zip(times[la], times[lb])]
        share = [(b - a) / b for a, b in zip(times[la], times[lb])]
        points.append(kb.value(place, cost, what="protocol cost per call (with minus without), us",
                               claimed=2.0 if m == 1 else None, tolerance_pct=25.0, original=original, line=157))
        points.append(kb.value(place, share, what="protocol cost as a share of the split-K call",
                               claimed=0.42 if m == 1 else None, tolerance_pct=20.0, unit="share",
                               original=original, line=156))
        points.append(kb.point(place, times[lb], times[lw], labels=(lb, lw), claim=None, line=156))
        if lb + " (again)" in times:
            points.append(kb.point(place, times[lb], times[lb + " (again)"], labels=(lb, lb + " (again)"),
                                   control=True, line=157))
            control = True
        notes.append(f"n={n} k={k} m={m} medians: " + ", ".join(
            f"{name} {sorted(v)[len(v) // 2]:.2f}" for name, v in times.items()))
    return {"points": points, "notes": notes,
            "finding": "the cost of aiter's split-K protocol (zero C, signal, spin, atomics) against the same "
                       "kernel without it, per call and as a share of the call"}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p["line"], p["place"], p.get("labels"), p.get("what"), round(p.get("median", p.get("ratio", 0)), 3),
              p.get("winner"))
    print("\n".join(r["notes"]))

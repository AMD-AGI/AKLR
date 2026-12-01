"""gemm/grid_pricing.md section 2, the gate and the price of a uniform split, on the delivered bf16 GEMM
N 1280 x K 7168 (67a621bfd7700a60), whose m <= 1024 row is E7's kernel (128x256 tiles, split 7, reduce in the launch,
partials packed 24-bit).

line 138 (unmarked): "Gate. Propose a split s only if eff(tiles*s) > eff(tiles) + 0.05; on ties take the smaller s
... Keep s = 1 in the candidate set and choose by measurement with a margin, so a split can never regress a shape."
line 160 (E7, E32, E33): "Price. The split recovers at most the idle part of the launch, t*(1-eff). The reduce costs
roughly (s*M*N*partial_bytes + M*N*out_bytes)/BW. If the reduce costs more than the idle time it recovers, no split
wins."

Arms: the delivered builder's m <= 1024 row forced at every m with only split_k changed (1, 2, 4, 7, 8; split 1
without the in-launch reduce), and at m > 1024 the delivered table row (an unsplit row: 128x256 stream-K at m <= 4096).
Each place: every s > 1 against s = 1 (claim: the gate's call), and the price model's call (BW 5 TB/s, partial 3 B).
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__02_2_split_k_gate_on_wave_quantization_then", "page": "gemm/grid_pricing.md",
        "statements": [138, 160]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
ROW = (128, 256, 64, 3, 7, 2, 4, 2, 7, False, 0, 0, 4, 0, ((0, 0), (0, 1), (1, 1), (1, 2)))
SPLITS = (1, 2, 4, 7, 8)
MS = (256, 893, 2048, 4096)
N, K, CU, BW = 1280, 7168, 256, 5.0e12


def cdiv(a, b):
    return -(-a // b)


def eff(wg):
    return wg / (CU * cdiv(wg, CU))


def row(s):
    r = list(ROW)
    r[4] = s
    if s == 1:
        r[12] = 0  # no in-launch reduce without a split
    return tuple(r)


def arm(s):
    mod = kb.load_dir(os.path.join(HERE, "n1280_base"))
    mod._CONFIGS = ((1 << 30, row(s)),)
    return mod.run


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in MS]))
    for case in task.cases:
        m = int(float(case.split("=")[1]))
        tiles = cdiv(m, 128) * (N // 256)
        arms = {f"128x256 split {s}": arm(s) for s in SPLITS}
        if m > 1024:
            arms["delivered row (unsplit)"] = kb.load_impl(TEMPLATE).run
        ok = {}
        for label, fn in arms.items():
            try:
                snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            except Exception as exc:
                notes.append(f"m={m} {label}: {type(exc).__name__}")
                continue
            notes.append(f"m={m} {label} snr {snr:.1f}")
            if snr >= 45.0:  # the delivered kernel reads ~49 dB against the baseline (bf16 rounding)
                ok[label] = fn
        times = kb.time_kernels(task, case, ok)
        one = "128x256 split 1"
        e1 = eff(tiles)
        # the gate's pick: the smallest s whose eff beats eff(tiles) by more than 0.05 and is the best eff
        cands = [s for s in SPLITS[1:] if eff(tiles * s) > e1 + 0.05]
        best_eff = max((eff(tiles * s) for s in cands), default=None)
        gate_pick = min((s for s in cands if eff(tiles * s) == best_eff), default=1)
        t1 = sorted(times[one])[len(times[one]) // 2] if one in times else None
        if m == 893:
            points.append(kb.point(dict(op="gemm", n=N, k=K, m=m, control=True), times[one], times[one],
                                   labels=(one, one + " again"), control=True, line=138))
        for s in SPLITS[1:]:
            lab = f"128x256 split {s}"
            if lab not in ok or one not in ok:
                continue
            es = eff(tiles * s)
            gate = "a" if es > e1 + 0.05 else "b"
            reduce_us = (s * m * N * 3 + m * N * 2) / BW * 1e6
            # the price rule only forbids: a reduce dearer than the idle time means no split wins; otherwise it allows
            price = "b" if reduce_us > t1 * (1 - e1) else None
            place = {"op": "gemm", "n": N, "k": K, "m": m, "splits": s, "tiles": tiles,
                     "eff_s1": round(e1, 3), "eff_s": round(es, 3), "gate_pick": gate_pick,
                     "reduce_us_est": round(reduce_us, 1)}  # the idle time is read per run: kept out of the place
            points.append(kb.point(place, times[lab], times[one], labels=(f"split-K {s}, reduce in launch", "no split"),
                                   claim=gate, original=(m == 893 and s == 7), line=138))
            if True:  # the price model's call at every place (line 160)
                points.append(kb.point(dict(place, model="price"), times[lab], times[one],
                                       labels=(f"split-K {s}, reduce in launch", "no split"), claim=price, line=160,
                                       idle_us=round(t1 * (1 - e1), 1)))
        if "delivered row (unsplit)" in ok:
            pick = f"128x256 split {gate_pick}"
            if pick in ok and gate_pick > 1:
                points.append(kb.point({"op": "gemm", "n": N, "k": K, "m": m, "splits": gate_pick, "tiles": tiles},
                                       times[pick], times["delivered row (unsplit)"],
                                       labels=(f"gate's pick: split-K {gate_pick}", "delivered row (128x256, no split, sk_g 256)"),
                                       claim=None, line=138))
        notes.append(f"m={m} tiles {tiles} gate_pick {gate_pick} medians " +
                     ", ".join(f"{k}: {sorted(v)[len(v) // 2]:.1f}" for k, v in times.items()))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p["place"], p["labels"], round(p["a_median"], 2), round(p["b_median"], 2), p["winner"], p["claim"])
    print(r["finding"])

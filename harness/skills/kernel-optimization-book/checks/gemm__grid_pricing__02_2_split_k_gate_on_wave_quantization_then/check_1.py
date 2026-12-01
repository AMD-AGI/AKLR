"""gemm/grid_pricing.md section 2, split-K gate / tail split, on the delivered bf16 GEMM N 7168 x K 35840.

line 194 (E9, E10): "Tail split. Split only the tiles of the ragged last round. ... If the whole-wave part and the
tail are two launches on one stream they run back to back, so each must be whole rounds by itself ... one round of
256x256 plus a one-round split-K tail beat a near-full two-round launch of 160-row tiles by ~8%."
line 138 (unmarked): "Propose a split s only if eff(tiles*s) > eff(tiles) + 0.05 ... a grid that is full but ragged
(1.5 or 3.5 rounds) qualifies too."
line 183 (E8, relation only): a uniform split nets out at zero where a tail split pays.

Arms (all from the delivered kernel gemm_n7168_k35840/7a3e4369839c9930; variants change only its table rows for
1024 < m <= 4096, folders beside this file):
  head+tail      delivered: 256x256 tiles over the largest multiple of 768 rows, the rest as a 256x224 split-4 launch
  one 256x256    one launch of 256x256 tiles, no split
  one 160x256    one launch of 160x256 tiles, GROUP_M 9 (E9's incumbent), no split
  uniform s2     one launch of 256x224 tiles, every tile split 2 (fold in the launch)
  head256+tail   head over the largest multiple of 256 rows (head not whole rounds), rest as the split-4 tail
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__02_2_split_k_gate_on_wave_quantization_then", "page": "gemm/grid_pricing.md",
        "statements": [194, 138, 183]}
HERE = os.path.dirname(os.path.abspath(__file__))
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k35840/7a3e4369839c9930.json"
MS = [int(x) for x in os.environ.get("CHECK1_MS", "1300,2048,2600,2732,3500,4096").split(",")]
CU = 256


def cdiv(a, b):
    return -(-a // b)


def eff(wg):
    return round(wg / (CU * cdiv(wg, CU)), 3)


def grids(m):
    """Workgroups each arm launches at m (computed from the tables)."""
    def ht(mult):
        main = m // mult * mult
        if main == 0 or m % mult == 0:
            return [cdiv(m, 256) * 28]
        return [main // 256 * 28, cdiv(m - main, 256) * 32 * 4]
    return {"head+tail": ht(768), "one 256x256": [cdiv(m, 256) * 28], "one 160x256": [cdiv(m, 160) * 28],
            "uniform s2": [cdiv(m, 256) * 32 * 2], "head256+tail": ht(256)}


def run():
    points, notes = [], []
    task = kb.Task(kb.schema_text(DELIVERED, workloads=[{"m": m} for m in MS]))
    arms = {"head+tail": kb.load_impl(DELIVERED).run}
    for label, folder in (("one 256x256", "k35840_one256"), ("one 160x256", "k35840_one160"),
                          ("uniform s2", "k35840_uni2"), ("head256+tail", "k35840_head256")):
        arms[label] = kb.load_dir(os.path.join(HERE, folder)).run
    for case in task.cases:
        m = int(float(case.split("=")[1]))
        g = grids(m)
        base_place = {"op": "gemm", "n": 7168, "k": 35840, "m": m}
        snr = {}
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)["out"]
            snr[label] = round(acc["snr_db"], 1)
        # bound: 60 dB against the baseline's output (the delivered kernel reads 83-96 dB here)
        ok = {lab: fn for lab, fn in arms.items() if snr[lab] >= 60.0}
        notes.append(f"m={m} snr {snr}")
        times = kb.time_kernels(task, case, ok)
        rounds = {lab: [round(len_ / CU, 2) for len_ in g[lab]] for lab in ok}
        desc = {lab: f"{lab} (rounds {'+'.join(str(r) for r in rounds[lab])})" for lab in ok}
        if m == 2732:
            points.append(kb.point(dict(base_place, control=True), times["head+tail"], times["head+tail"],
                                   labels=("head+tail", "head+tail again"), control=True, line=194))
        # line 194: head (whole round) + one-round tail against the one-launch alternatives
        whole = all(abs(r - round(r)) < 1e-9 or r == rounds["head+tail"][-1] for r in rounds["head+tail"][:-1]) \
            and len(g["head+tail"]) == 2 and g["head+tail"][0] % CU in (0, 252) or None
        for other, claim in (("one 160x256", "a"), ("one 256x256", "a"), ("uniform s2", "a")):
            if other in ok:
                claim_here = claim if m == 2732 or other != "one 160x256" else None
                points.append(kb.point(dict(base_place, wg_a=g["head+tail"], wg_b=g[other]),
                                       times["head+tail"], times[other],
                                       labels=(desc["head+tail"], desc[other]), claim=claim_here if m == 2732 else None,
                                       original=(m == 2732 and other == "one 160x256"), line=194))
        if "head256+tail" in ok and g["head256+tail"] != g["head+tail"]:
            # "each must be whole rounds by itself": head over 768-row multiples (252 tiles) vs 256-row multiples
            points.append(kb.point(dict(base_place, wg_a=g["head+tail"], wg_b=g["head256+tail"]),
                                   times["head+tail"], times["head256+tail"],
                                   labels=(desc["head+tail"], desc["head256+tail"]), claim=None, line=194))
        # line 138: the gate's prediction for split 2 against no split at the same 256-row tile height
        e1, e2 = eff(cdiv(m, 256) * 32), eff(cdiv(m, 256) * 32 * 2)
        gate = "a" if e2 > e1 + 0.05 else "b"
        if "uniform s2" in ok and "one 256x256" in ok:
          points.append(kb.point(dict(base_place, eff_s1_256x224=e1, eff_s2=e2, eff_s1_256x256=eff(g["one 256x256"][0])),
                               times["uniform s2"], times["one 256x256"],
                               labels=(desc["uniform s2"], desc["one 256x256"]), claim=gate, line=138))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    import json
    r = run()
    for p in r["points"]:
        print(p["place"], p["labels"], round(p["a_median"], 1), round(p["b_median"], 1), p["winner"], p["claim"])
    print(r["finding"])

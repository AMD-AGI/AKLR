"""moe/grouped_scheduling.md §9, line 286: "In one launch, CUs run different groups at the same time and their weight
slabs compete for L2 (inferred, not measured with L2 counters); per-group launches keep one slab hot".

The L2 half measured with L2 counters: rocprofv3 --pmc TCC_HIT_sum TCC_MISS_sum TCC_EA0_RDREQ_sum (whole-device
L2 hits, misses, and read requests sent past L2 to MALL/HBM) per _msplit dispatch, on the arms of check_1 (bf16 Triton
M-split grouped GEMM, grouped.py), the cache flushed by a 1 GiB write before each call, inside kb.quiet(). These are
counts, not times (kbcheck's timing ruler is in check_1). Value points: L2 hit rate per arm and place, and the
interleaved arm's L2 misses over the group-major arm's.
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__09_9_why_a_grouped_gemm_trails_one_large_ge",
        "page": "moe/grouped_scheduling.md", "statements": [286]}
HERE = Path(__file__).resolve().parent
PMC = ["TCC_HIT_sum", "TCC_MISS_sum", "TCC_EA0_RDREQ_sum"]


def _counters(tmp):
    man = Path(tmp) / "manifest.json"
    cmd = ["rocprofv3", "--pmc", *PMC, "--kernel-include-regex", "_msplit", "-d", str(Path(tmp) / "prof"),
           "-o", "run", "--output-format", "csv", "--", sys.executable, str(HERE / "l2_counters.py"), str(man)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=600)
    csvs = list((Path(tmp) / "prof").rglob("*counter_collection.csv"))
    import csv
    rows = []
    for f in csvs:
        rows += list(csv.DictReader(open(f)))
    per = defaultdict(dict)
    for r in rows:
        per[int(r["Dispatch_Id"])][r["Counter_Name"]] = float(r["Counter_Value"])
    disp = [per[i] for i in sorted(per)]
    return json.loads(man.read_text()), disp


def run():
    with tempfile.TemporaryDirectory() as tmp:
        manifest, disp = _counters(tmp)
    assert sum(m["dispatches"] for m in manifest) == len(disp), (len(disp), sum(m["dispatches"] for m in manifest))
    agg = defaultdict(lambda: defaultdict(list))
    i = 0
    for m in manifest:
        ds = disp[i:i + m["dispatches"]]
        i += m["dispatches"]
        if m["warm"]:
            continue
        tot = {c: sum(d.get(c, 0.0) for d in ds) for c in PMC}
        agg[(m["G"], m["per"], m["nk"])][m["arm"]].append(tot)
    points, notes = [], []
    for (G, per, nk), arms in agg.items():
        place = {"op": "grouped_gemm_msplit_bf16", "groups": G, "tokens_per_group": per, "n": nk, "k": nk,
                 "tiles_per_group": (per // 128) * (nk // 128), "slab_mib": nk * nk * 2 // 2 ** 20}
        line = []
        for arm, reps in arms.items():
            hit = [r["TCC_HIT_sum"] / (r["TCC_HIT_sum"] + r["TCC_MISS_sum"]) * 100 for r in reps]
            points.append(kb.value({**place, "arm": arm}, hit, what=f"L2 hit rate, {arm}", unit="%", line=286))
            ea = [r["TCC_EA0_RDREQ_sum"] for r in reps]
            points.append(kb.value({**place, "arm": arm}, ea, what=f"L2 read requests to MALL/HBM, {arm}",
                                   unit="count", line=286))
            line.append(f"{arm}: hit {statistics.median(hit):.1f}% ea_rd {statistics.median(ea):.3g}")
        notes.append(f"G={G} tok={per} nk={nk}: " + "; ".join(line))
    return {"points": points, "finding": " | ".join(notes)}


if __name__ == "__main__":
    r = run()
    print(r["finding"].replace(" | ", "\n"))

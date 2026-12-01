"""moe/grouped_group_mapping.md, section 4, line 129 (E2): "Signature of a static XCD imbalance, without reading code:
`SQ_INSTS_MFMA` identical and L2 requests within 0.007% (hit rate within 0.7 points) across token distributions,
`GRBM_GUI_ACTIVE` 13% apart, `SQ_BUSY_CU_CYCLES` only 0.7% apart. CUs were idle, not slow."

The original (Turbo MXFP4 grouped NT, gpt-oss token distributions) is not on this machine. The relation (a static
XCD imbalance shows as GRBM_GUI_ACTIVE apart while SQ_INSTS_MFMA is identical and SQ_BUSY_CU_CYCLES stays close) is
read on the Triton grouped GEMM of check_1 between its balanced arm (exit on raw bid, remap over live) and its
statically imbalanced arm (remap over the grid bound, exit on the remapped id), which issue the same tiles.
Ruler: rocprofv3 --pmc in a child process, per-dispatch counters, mean of the last 8 of 12 dispatches, under
kbcheck's card and quiet block (nothing else on the GPU). Counter ratios are reported as values (imbalanced over
balanced).
"""
import csv
import glob
import os
import statistics
import subprocess
import sys
import tempfile

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_group_mapping__04_4_exit_on_the_raw_block_id_remap_over_th",
        "page": "moe/grouped_group_mapping.md", "statements": [129]}
HERE = os.path.dirname(os.path.abspath(__file__))
COUNTERS = ["GRBM_GUI_ACTIVE", "SQ_BUSY_CU_CYCLES", "SQ_INSTS_MFMA", "SQ_WAVES"]
PLACES = [(32, 4096, 2944, 2944), (32, 512, 2944, 2944), (8, 16384, 2944, 2944)]


def profile(G, L, N, K, order, counter):
    out = tempfile.mkdtemp(prefix="kbprof_")
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    subprocess.run(["rocprofv3", "--pmc", counter, "-d", out, "-o", "run", "--output-format", "csv", "--",
                    sys.executable, os.path.join(HERE, "profile_arm.py"), str(G), str(L), str(N), str(K), str(order)],
                   check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=200)
    files = glob.glob(os.path.join(out, "**", "*counter_collection.csv"), recursive=True)
    rows = []
    for f in files:
        with open(f) as h:
            rows += [r for r in csv.DictReader(h) if "grouped_kernel" in r.get("Kernel_Name", "")]
    by = {}
    for r in rows:
        if r["Counter_Name"] == counter:
            by.setdefault(int(r["Dispatch_Id"]), 0.0)
            by[int(r["Dispatch_Id"])] += float(r["Counter_Value"])
    vals = [by[k] for k in sorted(by)][-8:]
    return statistics.mean(vals)


def run():
    points = []
    task = kb.Task(kb.schema_text("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json",
                                  workloads=[{"m": 1}]))
    with kb.card():
        for G, L, N, K in PLACES:
            M = G * L
            nb = -(-N // 256)
            grid = (-(-M // 256) + G) * nb
            live = (M // 256) * nb
            place = {"op": "grouped_gemm_nt", "G": G, "M_total": M, "N": N, "K": K, "BM": 256, "BN": 256,
                     "grid": grid, "live": live, "dead_ids": grid - live}
            got = {}
            for counter in COUNTERS:
                for order in (0, 1):
                    profile(G, L, N, K, order, counter)  # warm the Triton cache outside the quiet block
                    with kb.quiet(timeout=60):
                        got[(counter, order)] = profile(G, L, N, K, order, counter)
                ratio = got[(counter, 1)] / got[(counter, 0)] if got[(counter, 0)] else float("nan")
                points.append(kb.value(dict(place), [ratio], what=f"{counter}: remap over grid + exit remapped "
                                       f"over exit raw bid + remap over live", unit="ratio", line=129,
                                       balanced=got[(counter, 0)], imbalanced=got[(counter, 1)]))
    return {"points": points, "finding": "counter ratios of a statically XCD-imbalanced arm against a balanced arm "
                                         "issuing the same tiles"}

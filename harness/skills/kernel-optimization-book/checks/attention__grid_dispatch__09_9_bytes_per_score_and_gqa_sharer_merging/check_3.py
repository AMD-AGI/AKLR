"""attention/grid_dispatch.md, section 9, the counter and clock parts.

line 164 (E22): "Extra K/V bytes can cost cycles rather than energy. Doubling them cost 3.69% wall with MFMA-busy
bit-identical and the clock flat; the cost sat in SQ_WAVE_CYCLES (+4.04%) and SQ_WAIT_ANY (+6.54%). Halving requests
by merging sharers (below) paid through the clock instead: read sclk and SQ_WAVE_CYCLES for every byte change."
line 168 (E23): "Two sharers per workgroup ... Forward at the power cap: 2.04% faster, TCP_TCC_READ_REQ -49.5%, clock
+8.7% at unchanged power, cycles +6.6%. The whole gain came through the clock."

Not kbcheck's ruler: a counter reading. Each arm of gqa.py runs N times in a subprocess under
`rocprofv3 --pmc GRBM_GUI_ACTIVE SQ_WAVE_CYCLES TCP_TCC_READ_REQ_sum --kernel-trace`, with the card held (kbcheck
card + quiet, nothing else on the GPU). The effective clock of a dispatch is GRBM_GUI_ACTIVE / kernel duration
(the XCD count cancels in every ratio given here). Each value is the ratio, per dispatch, of an arm's reading to the
median of the reference arm's: one-head 4-wave workgroups (bm128) are the reference of the merge (2 sharers, 8 waves)
and of the doubled K/V read; 2 sharers x bm128 in 8 waves the reference of the other splits of 256 rows (line 161:
"only the q rows one workgroup covers matter, not BLOCK_N or the number of heads it serves").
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

META = {"order": "attention__grid_dispatch__09_9_bytes_per_score_and_gqa_sharer_merging",
        "page": "attention/grid_dispatch.md", "statements": [161, 164, 168]}
HERE = os.path.dirname(os.path.abspath(__file__))
N = 6
COUNTERS = ["GRBM_GUI_ACTIVE", "SQ_WAVE_CYCLES", "TCP_TCC_READ_REQ_sum"]
ARMS = {"1 head/WG, 4 waves, bm128": (1, 128, 4, 0),
        "2 sharers/WG, 8 waves, bm128": (2, 128, 8, 0),
        "1 head/WG, 4 waves, bm128, K/V read twice": (1, 128, 4, 1),
        "4 sharers/WG, 8 waves, bm64": (4, 64, 8, 0),
        "1 head/WG, 8 waves, bm256": (1, 256, 8, 0),
        "1 head/WG, 4 waves, bm128 (2nd profile)": (1, 128, 4, 0)}
# (arm, reference arm, line, the ratio arm/reference the statement gives per quantity; None: it gives none)
COMPARE = [("1 head/WG, 4 waves, bm128 (2nd profile)", "1 head/WG, 4 waves, bm128", 0,   # the control
            {"TCP_TCC_READ_REQ_sum": 1.0, "clock": 1.0, "SQ_WAVE_CYCLES": 1.0, "kernel ns": 1.0}),
           ("2 sharers/WG, 8 waves, bm128", "1 head/WG, 4 waves, bm128", 168,
            {"TCP_TCC_READ_REQ_sum": 0.505, "clock": 1.087, "SQ_WAVE_CYCLES": None, "kernel ns": 1 / 1.0204}),
           ("1 head/WG, 4 waves, bm128, K/V read twice", "1 head/WG, 4 waves, bm128", 164,
            {"TCP_TCC_READ_REQ_sum": None, "clock": 1.0, "SQ_WAVE_CYCLES": 1.0404, "kernel ns": 1.0369}),
           # line 161: equal q rows per workgroup (256) and waves (8): equal K/V requests
           ("4 sharers/WG, 8 waves, bm64", "2 sharers/WG, 8 waves, bm128", 161,
            {"TCP_TCC_READ_REQ_sum": 1.0, "clock": None, "SQ_WAVE_CYCLES": None, "kernel ns": None}),
           ("1 head/WG, 8 waves, bm256", "2 sharers/WG, 8 waves, bm128", 161,
            {"TCP_TCC_READ_REQ_sum": 1.0, "clock": None, "SQ_WAVE_CYCLES": None, "kernel ns": None})]
PLACES = [(4, 8192, 64, 8, 64, 1, True), (4, 4096, 64, 8, 64, 0, False)]


def profile(B, S, HQ, HKV, D, causal, G, BM, W, DUP):
    out = tempfile.mkdtemp(prefix="kb9pmc_")
    cmd = ["rocprofv3", "--pmc", *COUNTERS, "--kernel-trace", "-d", out, "-o", "run", "-f", "csv", "--",
           sys.executable, os.path.join(HERE, "pmc_arm.py"), *map(str, (B, S, HQ, HKV, D, causal, G, BM, W, DUP, N))]
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    with kb.card(), kb.quiet(timeout=60):
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, cwd=out)
    per = {}
    for f in glob.glob(os.path.join(out, "**", "*counter_collection.csv"), recursive=True):
        for row in csv.DictReader(open(f)):
            if "_fwd" not in row.get("Kernel_Name", ""):
                continue
            per.setdefault(int(row["Dispatch_Id"]), {})[row["Counter_Name"]] = float(row["Counter_Value"])
    dur = {}
    for f in glob.glob(os.path.join(out, "**", "*kernel_trace.csv"), recursive=True):
        for row in csv.DictReader(open(f)):
            if "_fwd" in row.get("Kernel_Name", ""):
                dur[int(row["Dispatch_Id"])] = int(row["End_Timestamp"]) - int(row["Start_Timestamp"])
    ids = sorted(per)[-N:]
    return [dict(per[i], ns=dur.get(i)) for i in ids]


def run():
    points = []
    for B, S, HQ, HKV, D, causal, original in PLACES:
        pl = {"op": "gqa_attention_fwd", "batch": B, "seq": S, "n_heads": HQ, "n_kv_heads": HKV, "head_dim": D,
              "causal": bool(causal), "ruler": "rocprofv3 counters"}
        r = {label: profile(B, S, HQ, HKV, D, causal, *cfg) for label, cfg in ARMS.items()}

        def med(rows, key):
            return statistics.median(key(x) for x in rows)
        quantities = (("TCP_TCC_READ_REQ_sum", lambda x: x["TCP_TCC_READ_REQ_sum"]),
                      ("clock", lambda x: x["GRBM_GUI_ACTIVE"] / x["ns"]),
                      ("SQ_WAVE_CYCLES", lambda x: x["SQ_WAVE_CYCLES"]), ("kernel ns", lambda x: x["ns"]))
        for label, ref_label, line, claims in COMPARE:
            for what, key in quantities:
                base = med(r[ref_label], key)
                points.append(kb.value(pl, [key(x) / base for x in r[label]], unit="ratio",
                                       what=f"{what}: {label} / {ref_label}", claimed=claims[what],
                                       tolerance_pct=2.0, original=original, line=line or 168,
                                       control=(line == 0)))
    return {"points": points,
            "finding": "counter ratios of the merge and of the doubled K/V read against one head per 4-wave workgroup"}

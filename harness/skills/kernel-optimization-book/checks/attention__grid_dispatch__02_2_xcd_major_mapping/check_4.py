"""attention/grid_dispatch.md, section 2 "XCD-major mapping", line 82 (evidence E37, E9):

  "vL1D is a reuse level for sharers only while their working set fits. (E37) On a read probe, 8 sharers on one CU
   cut TCP_TCC_READ_REQ to 1/8 at up to 16 KiB per sharer, even read 3 us apart; read apart, 32 KiB kept about half
   of that saving and 64 KiB almost none. (E9) Placing the 8 GQA sharers of a forward tile on one CU cost 0.57%,
   with TCP_TCC_READ_REQ and TCC_HIT unchanged: one workgroup's own 32 KB K/V double buffer fills the vL1D."

The ruler here is the evidence's own, not kbcheck's clock: a profiler counter. vl1d/probe.hip (compiled at run time
with hipcc) runs 8 one-wave reader workgroups that each read the same `bytes` of one buffer (16-byte loads, default
cache policy), reader k starting k x stagger late (s_memrealtime, 100 MHz), either all 8 on one CU or one on each of
8 CUs of XCD 0. A stream CU mask is dropped under rocprofv3 (its queue interception says so), so the placement is
made inside a grid of 8192 workgroups: each reads its XCC_ID and HW_ID (SE, SH, CU) and the first 8 to land on CU K
(or the first on each of 8 CUs) read, the rest exit; the readers' places are recorded and asserted. rocprofv3
(--pmc TCP_TCC_READ_REQ_sum) reads each dispatch; a no-read arm on the same mask is taken off. The ratio one CU /
8 CUs per dispatch is the value. The whole thing runs with the card held and the pad quiet (kb.card, kb.quiet).
E9's part (the Primus-Turbo forward) is not on this machine.
"""
import csv
import os
import statistics
import subprocess
import sys; sys.path.insert(0, "/exp")
import tempfile
from pathlib import Path

import kbcheck as kb

META = {"order": "attention__grid_dispatch__02_2_xcd_major_mapping", "page": "attention/grid_dispatch.md",
        "statements": [82]}
HERE = Path(__file__).resolve().parent
DISPATCHES = 5
# (KiB a sharer, stagger us) -> the ratio E37 gives
CLAIMED = {(4, 0): 0.125, (16, 0): 0.125, (4, 3): 0.125, (16, 3): 0.125, (32, 0): 0.125, (32, 3): 0.554,
           (64, 0): 0.125, (64, 3): 0.922,
           # places the evidence did not read: between and past its sizes, and longer staggers
           (8, 30): None, (16, 10): None, (24, 3): None, (32, 1): None, (128, 0): None, (128, 3): None}


def counters(binary, tmp, mask, size, stagger, read):
    """TCP_TCC_READ_REQ_sum of each dispatch of the probe, and where its workgroups ran."""
    out = Path(tempfile.mkdtemp(dir=tmp))
    proc = subprocess.run(["rocprofv3", "--pmc", "TCP_TCC_READ_REQ_sum", "--kernel-include-regex", "sharers",
                           "--output-format", "csv", "-d", str(out), "-o", "p", "--",
                           str(binary), mask, str(size), str(stagger), str(DISPATCHES), str(int(read))],
                          capture_output=True, text=True, timeout=120)
    where = [line for line in proc.stdout.splitlines() if line.startswith("WHERE")]
    files = list(out.rglob("*counter_collection.csv"))
    if proc.returncode or not files or not where:
        raise RuntimeError(f"probe failed: {proc.returncode} {proc.stderr[-1500:]}")
    per = {}
    with open(files[0]) as handle:
        for row in csv.DictReader(handle):
            if row["Counter_Name"].startswith("TCP_TCC_READ_REQ"):
                per[int(row["Dispatch_Id"])] = per.get(int(row["Dispatch_Id"]), 0.0) + float(row["Counter_Value"])
    # per dispatch, the distinct (xcc, se, sh, cu) the 8 readers ran on; a missing reader reads as -1
    places = [sorted({w for w in line.split()[1:]}) for line in where]
    return [per[k] for k in sorted(per)], places


def run():
    points = []
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "probe"
        subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-w", "-o", str(binary), str(HERE / "vl1d" / "probe.hip")],
                       check=True, capture_output=True)
        with kb.card(), kb.quiet(timeout=60):
            base = {}
            for mask in ("one", "eight"):
                base[mask], _ = counters(binary, tmp, mask, 4096, 0, False)
            placement = {}
            for (kib, stagger), claimed in CLAIMED.items():
                got = {}
                for mask in ("one", "eight"):
                    got[mask], placement[mask] = counters(binary, tmp, mask, kib * 1024, stagger, True)
                b1, b8 = statistics.median(base["one"]), statistics.median(base["eight"])
                ratios = [(x - b1) / (y - b8) for x, y in zip(got["one"], got["eight"])]
                cus_one = sorted({len(p) for p in placement["one"]})
                cus_eight = sorted({len(p) for p in placement["eight"]})
                assert cus_one == [1] and cus_eight == [8], (placement, kib, stagger)
                assert all(not w.startswith("-") and w.split(":")[0] == "0" for p in placement["eight"] for w in p)
                points.append(kb.value({"op": "read probe", "kib_per_sharer": kib, "stagger_us": stagger,
                                        "sharers": 8}, ratios,
                                       what="TCP_TCC_READ_REQ, 8 sharers on one CU over on 8 CUs, net of no-read",
                                       unit="ratio", claimed=claimed, tolerance_pct=25.0, line=82,
                                       original=claimed is not None, one_cu_requests=got["one"], eight_cu_requests=got["eight"],
                                       distinct_cus_one=cus_one, distinct_cus_eight=cus_eight,
                                       placement_one=placement["one"][0], placement_eight=placement["eight"][0]))
    return {"points": points, "finding": "vL1D reuse of 8 sharers by working set and stagger, counter ratio"}

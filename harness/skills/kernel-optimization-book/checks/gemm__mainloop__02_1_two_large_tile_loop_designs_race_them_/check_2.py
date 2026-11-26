"""gemm/mainloop.md §1, line 90: "the 4-wave tile issues 1.5x fewer LDS reads per MAC ... (E2) the 8-wave/4-wave
LDS instruction ratio was 1.49x" (Turbo MXFP4, M=N=8192; Turbo is not on this machine).

Another ruler, built here: rocprofv3 counter collection (SQ_INSTS_LDS, SQ_INSTS_VALU_MFMA_MOPS_BF16 summed over the
GEMM's dispatch) of one call of each arm of check_1 (bf16, 256x256 tiles, 8-wave 2x4 vs 4-wave 2x2) at
m = n = k = 4096, run in a child process (lds_one.py) under `rocprofv3 --pmc`; and the arms' register and scratch
use from rocprofv3's kernel trace. These are counts, not times: no reading is taken outside kbcheck.
"""
import sys; sys.path.insert(0, "/exp")
import csv, glob, os, subprocess, tempfile
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__mainloop__02_1_two_large_tile_loop_designs_race_them_", "page": "gemm/mainloop.md",
        "statements": [90]}
HERE = Path(__file__).resolve().parent
SHAPE = (4096, 4096, 4096)


def _rows(arm, args):
    out = tempfile.mkdtemp(prefix="kbc_pmc_")
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    cmd = ["rocprofv3", *args, "--output-format", "csv", "-d", out, "-o", "r", "--",
           sys.executable, str(HERE / "lds_one.py"), arm, *map(str, SHAPE)]
    subprocess.run(cmd, check=True, env=env, capture_output=True, timeout=600)
    rows = []
    for f in glob.glob(f"{out}/**/*.csv", recursive=True):
        rows += [dict(r, _file=os.path.basename(f)) for r in csv.DictReader(open(f))]
    return [r for r in rows if "hgemm" in r.get("Kernel_Name", "")]


def counters(arm):
    res = {}
    for c in ("SQ_INSTS_LDS", "SQ_INSTS_VALU_MFMA_MOPS_BF16"):
        rows = [r for r in _rows(arm, ["--pmc", c]) if r.get("Counter_Name") == c]
        res[c] = sum(float(r["Counter_Value"]) for r in rows)
    tr = [r for r in _rows(arm, ["--kernel-trace"]) if "kernel_trace" in r["_file"]][0]
    res.update({k: tr.get(k) for k in tr if k in ("Arch_VGPR_Count", "Accum_VGPR_Count", "SGPR_Count",
                                                  "Scratch_Size", "LDS_Block_Size", "Private_Segment_Size",
                                                  "Group_Segment_Size", "Workgroup_Size")})
    return res


def run():
    c8, c4, c4b = counters("w8"), counters("w4"), counters("w4")
    lds = c8["SQ_INSTS_LDS"] / c4["SQ_INSTS_LDS"]
    mfma = c8["SQ_INSTS_VALU_MFMA_MOPS_BF16"] / max(c4["SQ_INSTS_VALU_MFMA_MOPS_BF16"], 1.0)
    place = {"op": "gemm", "m": SHAPE[0], "n": SHAPE[1], "k": SHAPE[2], "dtype": "bf16",
             "arms": "8-wave 2x4 half-tile ping-pong / 4-wave 2x2 full-tile, 256x256"}
    points = [kb.value(place, [lds], what="SQ_INSTS_LDS ratio 8-wave / 4-wave", claimed=1.49, unit="x", line=90),
              kb.value(place, [mfma], what="MFMA MOPS ratio 8-wave / 4-wave (same work: 1.0)", claimed=1.0,
                       unit="x", line=90),
              kb.value(place, [c4b["SQ_INSTS_LDS"] / c4["SQ_INSTS_LDS"]], what="control: SQ_INSTS_LDS ratio 4-wave / "
                       "4-wave, two collections", claimed=1.0, unit="x", control=True, line=90)]
    return {"points": points, "counters": {"w8": c8, "w4": c4},
            "finding": f"LDS instructions 8-wave/4-wave {lds:.2f}x, MFMA ops {mfma:.2f}x; regs w8 {c8} w4 {c4}"}

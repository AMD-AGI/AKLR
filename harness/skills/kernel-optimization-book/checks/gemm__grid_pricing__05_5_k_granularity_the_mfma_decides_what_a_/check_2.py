"""gemm/grid_pricing.md, section 5, line 286 (unmarked) and the counter half of line 290 (E19):

286: "Confirm the granule from counters: `SQ_INSTS_MFMA` should equal `M·N·K / (m·n·k of the instruction)`."
290: "`v_mfma_scale_f32_32x32x64_f8f6f4` occupies the matrix pipe exactly twice as long as
`v_mfma_scale_f32_16x16x128_f8f6f4` (`SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA` = 64 vs 32), so pipe time per FLOP
is unchanged".

A profiler-counter ruler, not kbcheck's timing: rocprofv3 --pmc on one call of each atom of the same 128x128 tile
of the delivered gemm_n6144_k1536 builder (mfma/kernel.py), bf16 16x16x32 against 32x32x16 (E19's fp8 grouped GEMM
is not on this machine). The card is held (kb.card + kb.quiet) while the profiled process runs, so no other kernel
adds to the device-wide counters. Values are the counters of the second (warm) dispatch of each atom.
"""
import sys; sys.path.insert(0, "/exp")
import csv, glob, os, subprocess, tempfile
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__grid_pricing__05_5_k_granularity_the_mfma_decides_what_a_",
        "page": "gemm/grid_pricing.md", "statements": [286, 290]}
HERE = Path(__file__).resolve().parent
SHAPES = [(4096, 6144, 1536), (1024, 6144, 512)]


def profile(m, n, k):
    out = tempfile.mkdtemp(prefix="kbpmc_")
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    cmd = ["rocprofv3", "--pmc", "SQ_INSTS_MFMA", "SQ_VALU_MFMA_BUSY_CYCLES", "--kernel-include-regex",
           "gemm_n6144", "-d", out, "-o", "pmc", "--output-format", "csv", "--",
           sys.executable, str(HERE / "mfma" / "count_helper.py"), str(m), str(n), str(k)]
    with kb.card(), kb.quiet(600):
        subprocess.run(cmd, env=env, check=True, capture_output=True, timeout=600)
    rows = []
    for f in glob.glob(f"{out}/**/*counter_collection.csv", recursive=True):
        rows += list(csv.DictReader(open(f)))
    # per dispatch: counter name -> value
    disp = {}
    for r in rows:
        disp.setdefault(int(r["Dispatch_Id"]), {})[r["Counter_Name"]] = float(r["Counter_Value"])
    ids = sorted(disp)
    assert len(ids) == 4, (len(ids), out)
    return {16: disp[ids[1]], 32: disp[ids[3]]}


def run():
    points = []
    for m, n, k in SHAPES:
        c = profile(m, n, k)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": "128x128x64, 4 stages, 2x2 waves"}
        for atom, (im, in_, ik) in ((16, (16, 16, 32)), (32, (32, 32, 16))):
            name = f"{atom}x{atom}x{ik} bf16 MFMA"
            insts = c[atom]["SQ_INSTS_MFMA"]
            busy = c[atom]["SQ_VALU_MFMA_BUSY_CYCLES"]
            points.append(kb.value(dict(place, atom=name), [insts], what="SQ_INSTS_MFMA",
                                   claimed=m * n * k / (im * in_ * ik), unit="instructions", line=286))
            points.append(kb.value(dict(place, atom=name), [busy / insts],
                                   what="SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA", unit="cycles", line=290))
            points.append(kb.value(dict(place, atom=name), [busy], what="SQ_VALU_MFMA_BUSY_CYCLES (total)",
                                   unit="cycles", line=290))
    return {"points": points, "finding": "MFMA instruction count and pipe-busy cycles per instruction by atom"}

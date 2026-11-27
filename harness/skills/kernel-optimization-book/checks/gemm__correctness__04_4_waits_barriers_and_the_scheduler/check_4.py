"""gemm/correctness.md, section "4. Waits, barriers and the scheduler".

line 140 (no evidence id; points to datapath.md section 4): "A ring barrier that lets a DMA refill a slot the waves
  have read must also wait `lgkmcnt(0)`; without it a bf16 GEMM gave wrong output only while another process shared
  the GPU (`datapath.md` section 4)."

Arms, copied from /shared/checks/gemm__datapath__04_4_waits_around_lds (the check of datapath.md line 126):
twin_delivered = delivered gemm_n8192_k4096 (326521f0, ring builder, `s_waitcnt vmcnt(N) lgkmcnt(0); s_barrier`),
twin_vmcnt_only = the same with `vmcnt(N)` only before the barrier (one line differs). race.py: per call a fresh `a`,
the kernel run twice, wrong = non-finite or rel. max error > 2e-2 against fp32 a @ b.T, differ = the two runs'
bits differ; contend=1 runs contend.py (bf16 8192^3 matmuls in a second process) for the whole loop, contend=0 runs
the calls in kbcheck quiet blocks (the kernel alone).
"""
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
from _common import ruler_control

META = {"order": "gemm__correctness__04_4_waits_barriers_and_the_scheduler", "page": "gemm/correctness.md",
        "statements": [140]}
HERE = Path(__file__).resolve().parent
CALLS = 300
ARM = {"twin_delivered": "ring, vmcnt(N) lgkmcnt(0) + barrier (delivered)",
       "twin_vmcnt_only": "ring, vmcnt(N) only + barrier"}
CELLS = ([("twin_vmcnt_only", m, 1) for m in (1, 2, 4, 16)] + [("twin_delivered", m, 1) for m in (1, 2, 4, 16)]
         + [("twin_vmcnt_only", m, 0) for m in (2, 4)])


def run():
    points, log = [], []
    for build, m, contend in CELLS:
        kb.take_gpu()
        out = subprocess.run([sys.executable, str(HERE / "race.py"), build, str(m), str(CALLS), str(contend), "8192", "4096"],
                             capture_output=True, text=True, timeout=400, env={**os.environ, "KBCHECK_NO_TRACER": "1"})
        line = [x for x in out.stdout.splitlines() if x.startswith("RACE ")]
        if not line:
            raise RuntimeError(f"race.py {build} m={m}: {out.stderr[-2000:]}")
        r = json.loads(line[0][5:])
        log.append(r)
        place = {"op": "gemm", "n": 8192, "k": 4096, "m": m, "arm": ARM[build],
                 "beside": "second process running bf16 matmuls" if contend else "alone (pad quiet)"}
        points.append(kb.value(place, [float(r["wrong"])], what=f"wrong calls of {CALLS}", unit="calls", line=140,
                               original=contend == 1))
        points.append(kb.value(dict(place, metric="differing bits"), [float(r["differ"])],
                               what=f"calls whose two runs differ in bits, of {CALLS}", unit="calls", line=140,
                               original=contend == 1))
    points.append(ruler_control(140))
    return {"points": points, "log": log,
            "finding": "; ".join(f"{r['folder']} m={r['m']} contend={r['contend']}: wrong {r['wrong']}, differ {r['differ']}"
                                 for r in log)}

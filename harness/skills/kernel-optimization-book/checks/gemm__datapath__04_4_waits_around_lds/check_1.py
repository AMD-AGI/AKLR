"""gemm/datapath.md §4 "Waits around LDS", line 126 (evidence E37):

"A ring barrier that lets the next DMA refill a slot the waves have read waits `lgkmcnt(0)` as well as `vmcnt`. ...
Write `s_waitcnt vmcnt(N) lgkmcnt(0)` before the barrier, or keep one spare ring slot between the slot read and the
slot refilled. A bf16 GEMM with N 4096 x K 8192, whose barriers waited `vmcnt` only ... gave wrong output at m=2 in
10 of 2000 calls ... while another process ran matmuls on the same GPU; with `lgkmcnt(0)` added ..., 0 and 0. Run
alone, 300 calls each at m 1, 2, 4 and 8 were right."

Arms (all the ring builder of the delivered kernels, `_GEMV` rows of `_CONFIGS`; one change each, see diff):
  ring_delivered / twin_delivered : delivered gemm_n4096_k8192 (2e78c2ee) / gemm_n8192_k4096 (326521f0), wait
                                    `vmcnt(N) lgkmcnt(0)` + s_barrier, refill of the slot read one stage earlier
  ring_vmcnt_only / twin_vmcnt_only: the same with `vmcnt(N)` only before the s_barrier
  ring_spare_slot                  : `vmcnt` only, but the refill is issued NS-2 stages ahead (one spare slot)
Race counts by race.py (subprocess per build/m: fresh `a` each call, run twice, bits + fp32 reference), beside
contend.py (bf16 8192^3 matmuls on another process) or alone in kbcheck quiet blocks. Cost of the wait: kbcheck
paired rounds of the delivered build against the vmcnt-only and spare-slot builds.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "gemm__datapath__04_4_waits_around_lds", "page": "gemm/datapath.md", "statements": [126]}
HERE = Path(__file__).resolve().parent
CALLS = 600
BIG = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n4096_k8192/2e78c2ee72697c18.json"
TWIN = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n8192_k4096/326521f04ca6707a.json"
ARM = {"ring_delivered": "ring, vmcnt(N) lgkmcnt(0) + barrier", "twin_delivered": "ring, vmcnt(N) lgkmcnt(0) + barrier",
       "ring_vmcnt_only": "ring, vmcnt(N) only + barrier", "twin_vmcnt_only": "ring, vmcnt(N) only + barrier",
       "ring_spare_slot": "ring, vmcnt only + one spare slot"}

# (build, n, k, m, contend)
RACES = (
    [("ring_vmcnt_only", 4096, 8192, m, 1) for m in (1, 2, 4, 8)]
    + [("ring_delivered", 4096, 8192, m, 1) for m in (1, 2, 4, 8)]
    + [("ring_vmcnt_only", 4096, 8192, m, 0) for m in (1, 2, 4, 8)]
    + [("ring_spare_slot", 4096, 8192, m, 1) for m in (2, 8)]
    + [("twin_vmcnt_only", 8192, 4096, m, 1) for m in (1, 2, 4, 8, 16)]
    + [("twin_delivered", 8192, 4096, m, 1) for m in (1, 2, 4, 8, 16)]
)


def race(build, n, k, m, contend):
    out = subprocess.run([sys.executable, str(HERE / "race.py"), build, str(m), str(CALLS), str(contend), str(n),
                          str(k)], capture_output=True, text=True, timeout=300)
    line = [x for x in out.stdout.splitlines() if x.startswith("RACE ")]
    if not line:
        raise RuntimeError(f"race.py {build} m={m}: {out.stderr[-2000:]}")
    return json.loads(line[0][5:])


def run():
    points = []
    log = []
    for build, n, k, m, contend in RACES:
        r = race(build, n, k, m, contend)
        log.append(r)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "arm": ARM[build],
                 "beside": "second process running bf16 matmuls" if contend else "alone (pad quiet)"}
        orig = (n, k, m) == (4096, 8192, 2) and build != "ring_spare_slot"
        points.append(kb.value(place, [float(r["wrong"])], what=f"wrong calls of {CALLS}", unit="calls",
                               original=orig, line=126))
        points.append(kb.value(dict(place, metric="differing bits"), [float(r["differ"])],
                               what=f"calls whose two runs differ in bits, of {CALLS}", unit="calls", original=orig,
                               line=126))

    # what the wait costs: delivered against vmcnt-only and spare-slot, kbcheck paired rounds
    for tmpl, n, k, ms, pre in ((BIG, 4096, 8192, (1, 2, 8), "ring"), (TWIN, 8192, 4096, (2, 16), "twin")):
        task = kb.Task(kb.schema_text(tmpl, workloads=[{"m": m} for m in ms]))
        arms = {b: kb.load_dir(HERE / b) for b in ([f"{pre}_delivered", f"{pre}_vmcnt_only"]
                                                    + (["ring_spare_slot"] if pre == "ring" else []))}
        for case in task.cases:
            m = int(case.split("=")[1])
            for b, mod in arms.items():
                acc = kb.accuracy(task, mod.run, case)
                log.append({"acc": b, "case": case, "snr_db": next(iter(acc.values())).get("snr_db")})
            kernels = {b: mod.run for b, mod in arms.items()}
            kernels["delivered_again"] = arms[f"{pre}_delivered"].run
            t = kb.time_kernels(task, case, kernels)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            d = f"{pre}_delivered"
            points.append(kb.point(place, t[d], t[f"{pre}_vmcnt_only"],
                                   labels=(ARM[d], ARM[f"{pre}_vmcnt_only"]), line=126))
            if pre == "ring":
                points.append(kb.point(place, t[d], t["ring_spare_slot"],
                                       labels=(ARM[d], ARM["ring_spare_slot"]), line=126))
            if m == 2:
                points.append(kb.point(place, t[d], t["delivered_again"], labels=(ARM[d], ARM[d] + " (again)"),
                                       control=True, line=126))
    return {"points": points, "log": log,
            "finding": "vmcnt-only ring barriers give wrong and non-repeatable outputs beside another GPU process "
                       "(N4096xK8192 at m 2 only; N8192xK4096 at m 1, 2, 4 in about half the calls), none alone; "
                       "lgkmcnt(0) or one spare slot removes them; see the timing points for the cost"}

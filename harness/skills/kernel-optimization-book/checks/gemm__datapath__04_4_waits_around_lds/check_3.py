"""gemm/datapath.md §4 "Waits around LDS", line 151 (evidence E5, E29, E36):

"After an intrinsic LDS DMA, the compiler drains everything before your `ds_read`. It cannot prove which reads alias
the DMA's destination, so it inserts `s_waitcnt vmcnt(0)`. Turbo issues those `ds_read`s in inline asm and supplies
the wait itself ... In Turbo's 8-wave fp8 TN kernel, moving only A's reads from the intrinsic into asm with `vmcnt(3)`
gave +15.6% at 8192x8192x28672 and +7.4% at K = 4096. ..."

Turbo's kernel is not on this machine. The relation (a compiler-visible LDS DMA makes the compiler insert vmcnt
waits before the LDS reads, and that costs time against a counted wait of one's own) is measured on the delivered
ring builder (gemm_n4096_k8192 2e78c2ee, gemm_n8192_k4096 326521f0, `_GEMV` rows), whose DMA is inline asm the
compiler does not see and whose wait is its own `s_waitcnt vmcnt(N) lgkmcnt(0)` + s_barrier:
  *_delivered     : asm `buffer_load_dwordx4 ... lds`, the kernel's counted wait only
  *_intrinsic_dma : the same DMA as `rocdl.raw_ptr_buffer_load_lds` (the compiler sees it), same asm wait kept
ISA: isa_waits.py counts compiler-inserted vmcnt waits in the final ISA. Time: kbcheck paired rounds.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "gemm__datapath__04_4_waits_around_lds", "page": "gemm/datapath.md", "statements": [151]}
HERE = Path(__file__).resolve().parent
BIG = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n4096_k8192/2e78c2ee72697c18.json"
TWIN = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n8192_k4096/326521f04ca6707a.json"
ASM = "ring, asm LDS DMA + own counted wait"
INTR = "ring, intrinsic LDS DMA (compiler-inserted waits)"


def isa(folder, m, n, k):
    out = subprocess.run([sys.executable, str(HERE / "isa_waits.py"), str(HERE / folder), str(m), str(n), str(k)],
                         capture_output=True, text=True, timeout=600)
    line = [x for x in out.stdout.splitlines() if x.startswith("ISA ")]
    if not line:
        raise RuntimeError(out.stderr[-2000:])
    return json.loads(line[0][4:])


def run():
    points, log = [], []
    for tmpl, n, k, ms, pre in ((BIG, 4096, 8192, (1, 2, 4, 8), "ring"), (TWIN, 8192, 4096, (2, 8, 16), "twin")):
        for m in ms:
            for folder, label in ((f"{pre}_delivered", ASM), (f"{pre}_intrinsic_dma", INTR)):
                f = isa(folder, m, n, k)
                log.append({"isa": folder, "m": m, **f})
                place = {"op": "gemm", "n": n, "k": k, "m": m, "arm": label}
                points.append(kb.value(dict(place, metric="compiler vmcnt waits"),
                                       [float(f["compiler_vmcnt_waits"])],
                                       what="compiler-inserted s_waitcnt vmcnt(...) in the final ISA", unit="count",
                                       line=151))
                points.append(kb.value(dict(place, metric="compiler vmcnt(0)"), [float(f["compiler_vmcnt0"])],
                                       what="of them vmcnt(0)", unit="count", line=151))
        task = kb.Task(kb.schema_text(tmpl, workloads=[{"m": m} for m in ms]))
        arms = {ASM: kb.load_dir(HERE / f"{pre}_delivered"), INTR: kb.load_dir(HERE / f"{pre}_intrinsic_dma")}
        for case in task.cases:
            m = int(case.split("=")[1])
            snr = {lab: next(iter(kb.accuracy(task, mod.run, case).values())).get("snr_db") for lab, mod in arms.items()}
            log.append({"case": case, "n": n, "snr_db": snr})
            if not snr[INTR] or snr[INTR] < min(30.0, snr[ASM] - 3):
                raise RuntimeError(f"intrinsic-DMA arm wrong at n={n} {case}: {snr}")
            kernels = {lab: mod.run for lab, mod in arms.items()}
            if m == 2:
                kernels[ASM + " (again)"] = arms[ASM].run
            t = kb.time_kernels(task, case, kernels)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            points.append(kb.point(place, t[ASM], t[INTR], labels=(ASM, INTR), claim="a", line=151))
            if m == 2:
                points.append(kb.point(place, t[ASM], t[ASM + " (again)"], labels=(ASM, ASM + " (again)"),
                                       control=True, line=151))
    return {"points": points, "log": log,
            "finding": "compiler-visible LDS DMA in the delivered ring: see ISA counts and the timing points"}

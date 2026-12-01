"""gemm/measurement.md section 3 "Warmup, clocks and load", line 106.

line 106 (E11): "Check for another tenant before timing (`rocm-smi --showuse`, `--showpids`). With the GPU 90-96% busy
  from another process, readings were up to 4x slow (223 against ~56 us) and scattered up to 9x within one cell
  (7.72-68.83 us): discard them, do not average them."

E11's place: the Kimi-K3 bf16 GEMM N 1280 x K 7168 at m=16 and m=2732 on a FlyDSL kernel; the delivered FlyDSL
gemm_n1280_k7168 kernel (67a621bf) is read here at m=16, 2732 and 16384. The other tenant is tenant.py, a second
process of this check running bf16 4096^3 GEMMs about 90% of the time (bursts of ~9 ms) while a flag file exists.
Every round reads the kernel once with the tenant off and once with it on (order alternating), both inside one
kbcheck quiet block (pad and worker stopped), so the pair is two conditions of the same round. rocm-smi --showuse is
read in the same block with the tenant off and on.
"""
import os, re, statistics, subprocess, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__03_3_warmup_clocks_and_load", "page": "gemm/measurement.md",
        "statements": [106]}
HERE = Path(__file__).resolve().parent
KERNEL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
ROUNDS = 8


def gpu_use():
    out = subprocess.run(["rocm-smi", "--showuse"], capture_output=True, text=True, timeout=60).stdout
    m = re.search(r"GPU use \(%\):\s*(\d+)", out)
    return float(m.group(1)) if m else float("nan")


def run():
    import torch
    points = []
    task = kb.Task(kb.schema_text(KERNEL, workloads=[{"m": 16}, {"m": 2732}, {"m": 16384}]))
    kernel = kb.load_impl(KERNEL)
    flag = Path(tempfile.mkdtemp(prefix="kbtenant_")) / "on"
    child = subprocess.Popen([sys.executable, str(HERE / "tenant.py"), str(flag), "0.9"],
                             stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "ready"
        clock = task.clock()
        use_off, use_on = [], []
        for case in task.cases:
            m = int(case.split("=")[1])
            acc = kb.accuracy(task, kernel.run, case)
            print(case, acc, flush=True)
            call = task.kernel_call(case)
            fn = lambda: kernel.run(**call)
            for _ in range(3):
                fn()
            clock.graph_reading(fn)
            alone, shared = [], []
            for r in range(ROUNDS):
                with kb.card(), kb.quiet():
                    for on in ((False, True) if r % 2 == 0 else (True, False)):
                        if on:
                            flag.touch(); time.sleep(0.3)
                        reading = 1000.0 * clock.graph_reading(fn)
                        if on and r < 2:
                            use_on.append(gpu_use())
                        if on:
                            flag.unlink(); time.sleep(0.1)
                        elif r < 2:
                            use_off.append(gpu_use())
                        (shared if on else alone).append(reading)
            place = {"op": "gemm", "n": 1280, "k": 7168, "m": m, "kernel": "FlyDSL gemm_n1280_k7168 67a621bf"}
            points.append(kb.point({**place, "tenant": "bf16 4096^3 GEMMs ~90% duty"}, alone, shared,
                                   labels=("GPU to itself", "another process ~90% busy"), claim="a",
                                   line=106, original=m in (16, 2732)))
            points.append(kb.value({**place, "tenant": "bf16 4096^3 GEMMs ~90% duty"},
                                   [max(shared) / min(shared)], what="max/min of the readings with the tenant",
                                   unit="x", line=106))
            points.append(kb.value({**place, "tenant": "none"}, [max(alone) / min(alone)],
                                   what="max/min of the readings without the tenant", unit="x", line=106))
            if m == 2732:
                t = kb.time_kernels(task, case, {"copy 1": kernel.run, "copy 2": kernel.run}, rounds=8)
                points.append(kb.point(place, t["copy 1"], t["copy 2"], labels=("copy 1", "copy 2"),
                                       control=True, line=106))
        points.append(kb.value({"op": "rocm-smi --showuse", "tenant": "none, pad stopped"}, use_off,
                               what="GPU use %", unit="%", line=106))
        points.append(kb.value({"op": "rocm-smi --showuse", "tenant": "bf16 GEMMs ~90% duty"}, use_on,
                               what="GPU use %", unit="%", claimed=90.0, line=106))
    finally:
        flag.unlink(missing_ok=True)
        child.kill()
        child.wait()
    return {"points": points, "finding": "see verdict lines"}

"""gemm/grid_pricing.md, section 7 "Bound the gain before building: the illegal arm".

line 338: "For any proposal that shortens a wait, removes a transfer or skips work, first build an arm that removes
it entirely -- the results are wrong, the time is the ceiling. Prove the arm really compiled in with an output
checksum (an absurd sum shows it did) ..."  (unmarked)
line 342 (E25): "Removing the whole first prologue wait bounded the gain at 0.72%, so a half-wait reorganization was
worth at most an estimated ~0.35% and was not built."  (E25: Turbo MXFP4 dense GEMM, Llama out_proj_dgrad; that
kernel is not on this machine)

The relation is measured on a kernel that is here: the bf16 GEMM n 3072, k 1024 of /shared/ab_kernels/p3A (one tile
per workgroup, an LDS ring filled by buffer_load...lds DMA, one entry barrier `s_waitcnt vmcnt(ENTRY_WAIT)` before the
first K block's reads). Three copies differ in one constant (_ENTRY_DROP):
  full: the delivered entry wait (stage 0 complete);
  half: the entry wait leaves half of stage 0's DMAs outstanding (illegal: a "half-wait");
  none: vmcnt(63), no wait on the k=0 prefill at all (illegal: the ceiling).
Every later wait is unchanged. The outputs' |sum| and SNR against the baseline prove each illegal arm is live.
Axes: k (1024, 4096, 8192: 16, 64, 128 K steps per tile; the kernel's run() was opened to these k, its tiles
per m unchanged), m (512..16384 -> tile shape, ring depth RING 3/4 vs A3 three-stage A ring, and 1..several 256-CU rounds); K steps
per tile: the prologue's share of a tile falls as k grows.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__07_7_bound_the_gain_before_building_the_ill", "page": "gemm/grid_pricing.md",
        "statements": [338, 342]}

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (k, m) (k 8192 m 16384 dropped: 564 us a call kept the check near 15 min; its one run read a tie): k 1024 at every m the kernel has a tile for; k 4096 and 8192 (64 and 128 K steps per tile, B 24 and 48 MiB)
PLACES = [(1024, m) for m in (512, 1024, 2048, 4096, 8192, 16384)] + [(4096, 2048), (8192, 512), (8192, 2048)]
FULL, HALF, NONE = "full entry wait (stage 0 complete)", "half entry wait (half of stage 0 outstanding, illegal)", \
    "no entry wait on the k=0 prefill (illegal)"


def absum(task, run, case):
    import torch
    with kb.card():
        call = task.kernel_call(case)
        run(**call)
        torch.cuda.synchronize()
        return float(call["out"].double().abs().sum())


ISA_PROBE = r"""
import os, re, sys, glob, tempfile
d = tempfile.mkdtemp(prefix="kbisa_")
os.environ.update(FLYDSL_RUNTIME_ENABLE_CACHE="0", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=d)
sys.path.insert(0, "/exp")
import kbcheck as kb
kb.load_dir(sys.argv[1])._plan(2048, 3072, 1024)
isa = open(glob.glob(d + "/*/22_final_isa.s")[0]).read()
print(re.findall(r"s_waitcnt vmcnt\((\d+)\) lgkmcnt\(0\)\s*\n\s*s_barrier", isa)[0])
"""


def entry_vmcnt(v):
    """The entry barrier's vmcnt in the ISA each arm compiles to (m 2048, k 1024), compiled uncached in a child
    process: the proof that the illegal arm reached the binary when its output cannot show it."""
    import subprocess
    out = subprocess.run([sys.executable, "-c", ISA_PROBE, os.path.join(HERE, v)], capture_output=True, text=True,
                         timeout=600)
    return out.stdout.strip().splitlines()[-1] if out.stdout.strip() else "probe failed: " + out.stderr[-300:]


def run():
    isa = {v: entry_vmcnt(v) for v in ("full", "half", "none")}
    tasks = {}
    for k, m in PLACES:
        tasks.setdefault(k, []).append({"m": m})
    tasks = {k: kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": k}, workloads=w)) for k, w in tasks.items()}
    arms = {v: kb.load_dir(os.path.join(HERE, v)) for v in ("full", "half", "none")}
    points, notes = [], [f"entry barrier vmcnt in the ISA at m 2048, k 1024: {isa}"]
    for k, m in PLACES:
        task, case = tasks[k], f"m={m}"
        place = {"op": "gemm", "n": 3072, "k": k, "m": m,
                 "kernel": f"p3A four-wave LDS-ring tile, {k // 64} K steps per tile"}
        live = {}
        for v, mod in arms.items():
            acc = kb.accuracy(task, mod.run, case)["out"]
            live[v] = {"snr_db": acc["snr_db"], "absum": absum(task, mod.run, case)}
        notes.append(f"k={k} m={m} {live}")
        if live["full"]["snr_db"] < 30:
            raise RuntimeError(f"delivered arm wrong at {case}: {live['full']}")
        runs = {"full": arms["full"].run, "half": arms["half"].run, "none": arms["none"].run}
        if (k, m) == (1024, 2048):
            runs["full_again"] = arms["full"].run
        t = kb.time_kernels(task, case, runs)
        # 338: the illegal arm is the ceiling: it cannot be slower than the delivered wait
        points.append(kb.point(place, t["none"], t["full"], labels=(NONE, FULL), claim="a", line=338,
                               live=live, isa_entry_vmcnt=isa))
        # 342: the half wait gains at most about half of the ceiling: half sits between none and full
        points.append(kb.point(place, t["half"], t["full"], labels=(HALF, FULL), claim=None, line=342))
        points.append(kb.point(place, t["none"], t["half"], labels=(NONE, HALF), claim=None, line=342))
        gain = [100.0 * (f - n) / f for f, n in zip(t["full"], t["none"])]
        points.append(kb.value(place, gain, what="ceiling: gain of removing the entry wait, % of full", unit="%",
                               line=342))
        if (k, m) == (1024, 2048):
            points.append(kb.point(place, t["full"], t["full_again"], labels=(FULL, FULL + " (again)"),
                                   control=True, line=338))
    return {"points": points, "notes": notes,
            "finding": "the ceiling of removing the k=0 entry wait on the p3A bf16 GEMM, per k and m"}


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=1, default=str)[:4000])

"""gemm/mainloop.md §7, line 317 (E19, E34, E45):
"Fully unrolling a short K loop needs VGPR headroom; headroom alone does not make it pay. (E19) At 12-24 K steps:
~1-5% faster on ~100-VGPR tiles, ~40% slower on one 256-VGPR tile (spills 9 -> 59) and about 1% slower on another
... (E34) At m 256-4096 on bf16: at N=128, K=6144 unrolling together with a new K-start rotation took m=1024 from
10.21 to 10.01 us, and unrolling alone tied at m=512 and lost 0.7% at m=2048 ..."

Arms: the delivered FlyDSL kernels of gemm_n2304_k1536 (E19's kernel) and gemm_n128_k6144 (E34's), each against a
copy that differs only in the unroll knob (UNR / UNROLL), kept beside this file. VGPR and spill counts are read
from the final ISA FlyDSL dumps for each arm and reported as values.
"""
import glob
import os
import re
import sys
import tempfile

DUMP = tempfile.mkdtemp(prefix="kbcheck_isa_")
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402
import torch  # noqa: E402

META = {"order": "gemm__mainloop__08_7_occupancy_and_allocation_knobs", "page": "gemm/mainloop.md", "statements": [317]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N2304 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2304_k1536/595f5d5c86d5c218.json"
N128 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n128_k6144/c58e9c0252303d4c.json"


def isa_regs(folder):
    for path in glob.glob(folder + "/**/*final_isa*", recursive=True):
        text = open(path, errors="ignore").read()
        v = re.findall(r"\.vgpr_count:\s+(\d+)", text)
        s = re.findall(r"\.vgpr_spill_count:\s+(\d+)", text)
        if v:
            return int(v[0]), int(s[0]) if s else 0
    return None, None


def compile_and_check(task, case, label, mod, min_snr):
    folder = os.path.join(DUMP, f"{case}_{label}")
    os.environ["FLYDSL_DUMP_DIR"] = folder
    mod.run(**task.kernel_call(case))  # compiles the arm alone: the folder gets its ISA only
    torch.cuda.synchronize()
    os.environ["FLYDSL_DUMP_DIR"] = folder + "_rest"
    acc = kb.accuracy(task, mod.run, case)
    snr = acc["out"]["snr_db"]
    print(case, label, acc, flush=True)
    assert snr >= min_snr, (case, label, snr)
    return isa_regs(folder)


def shape(points, n, k, impl, places, rolled_dir, unrolled_dir, delivered_unrolled, k_steps, claims, control_m,
          originals):
    task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in places]))
    delivered = kb.load_impl(impl)
    rolled_variant = kb.load_dir(os.path.join(HERE, rolled_dir))
    unrolled_variant = rolled_variant if unrolled_dir == rolled_dir else kb.load_dir(os.path.join(HERE, unrolled_dir))
    for case in task.cases:
        m = int(case.split("=")[1])
        # one arm is the delivered kernel, the other its copy with the unroll knob turned the other way
        unrolled_mod, rolled_mod = (delivered, rolled_variant) if delivered_unrolled[m] else (unrolled_variant, delivered)
        regs = {}
        for label, mod in (("unrolled", unrolled_mod), ("rolled", rolled_mod)):
            # bound: 40 dB SNR against the baseline (the delivered kernels read 46.5-90 dB at these cases; both arms
            # of every place read within 0.1 dB of each other when this check was written)
            regs[label] = compile_and_check(task, case, label, mod, 40.0)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "k_steps": k_steps[m]}
        for label in ("unrolled", "rolled"):
            v, s = regs[label]
            if v is not None:  # no ISA dump (a compile served from a cache): no register reading
                points.append(kb.value({**place, "arm": label}, [float(v)], what=f"vgpr_count ({label}; spills {s})",
                                   unit="vgpr", line=317))
        arms = {"K loop fully unrolled": unrolled_mod.run, "K loop rolled": rolled_mod.run}
        if m == control_m:
            arms["K loop rolled (control copy)"] = rolled_mod.run
        times = kb.time_kernels(task, case, arms)
        points.append(kb.point(place, times["K loop fully unrolled"], times["K loop rolled"],
                               labels=("K loop fully unrolled", "K loop rolled"), claim=claims[m],
                               original=m in originals, line=317))
        if m == control_m:
            points.append(kb.point(place, times["K loop rolled"], times["K loop rolled (control copy)"],
                                   labels=("K loop rolled", "K loop rolled (control copy)"), control=True, line=317))


def run():
    points = []
    # gemm_n2304_k1536 (E19's kernel): delivered UNR=1 at m <= 4096 (BM 64 x BN 128, 12 K steps of 128 at m <= 1024;
    # BM 144 x BN 192, 24 K steps of 64 up to 4096), UNR=0 on the 448 x 192 tile (24 K steps) up to 12288
    shape(points, 2304, 1536, N2304, [893, 2732, 4096, 9397], "n2304_unr0", "n2304_unr1",
          {893: True, 2732: True, 4096: True, 9397: False}, {893: 12, 2732: 24, 4096: 24, 9397: 24},
          {893: "a", 2732: "a", 4096: "a", 9397: "b"}, control_m=893, originals={893, 2732, 9397})
    # gemm_n128_k6144 (E34's kernel): delivered UNROLL False at m=512, True at 1024 and 2048; the variant flips it
    shape(points, 128, 6144, N128, [512, 1024, 2048], "n128_unroll_flip", "n128_unroll_flip",
          {512: False, 1024: True, 2048: True}, {512: 24, 1024: 12, 2048: 16},
          {512: "tie", 1024: None, 2048: "b"}, control_m=None, originals={512, 1024, 2048})
    return {"points": points, "finding": "see verdict: unrolled vs rolled K loop on two delivered bf16 GEMMs"}

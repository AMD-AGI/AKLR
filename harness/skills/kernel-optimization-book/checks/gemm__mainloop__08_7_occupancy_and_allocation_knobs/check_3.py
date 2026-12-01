"""gemm/mainloop.md §7, line 311 (E21, E22, E23, E44), the part that is a general relation:
"Reach a register tier by shortening A's live range, not by a hint; race the extra wave, it can cost more than it
gives. ... `waves_per_eu=3` on the old loop spilled 210 VGPRs and ran 2.4x slower (E23) ... the hint without it:
128 VGPRs with 43 spilled (0.5498 against 0.4411 ms) (E21)."

The statement's kernels (fused-MoE fp8 x MXFP4 expert GEMMs with aiter's prefetch_full_a_from_lds, and a HIP
microbenchmark) are not on this machine. What is measured here is the relation the statement's advice rests on: a
`waves_per_eu` hint that asks for one tier more than the loop's registers allow, on two delivered bf16 GEMMs.
Arms: the delivered kernel against a copy that differs only in the hint (n28672_wpe3: 2 -> 3 waves per SIMD on a
226-250 VGPR persistent loop; n2304_wpe5: no hint -> 5 on a ~102-VGPR tile). Registers from the final ISA.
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

META = {"order": "gemm__mainloop__08_7_occupancy_and_allocation_knobs", "page": "gemm/mainloop.md", "statements": [311]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N28672 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n28672_k512/1bb4b87c023603b1.json"
N2304 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2304_k1536/595f5d5c86d5c218.json"


def isa_regs(folder):
    for path in glob.glob(folder + "/**/*final_isa*", recursive=True):
        text = open(path, errors="ignore").read()
        v = re.findall(r"\.vgpr_count:\s+(\d+)", text)
        s = re.findall(r"\.vgpr_spill_count:\s+(\d+)", text)
        if v:
            return int(v[0]), int(s[0]) if s else 0
    return None, None


def shape(points, n, k, impl, variant_dir, places, base_label, hint_label, control_m):
    task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in places]))
    arms = {base_label: kb.load_impl(impl), hint_label: kb.load_dir(os.path.join(HERE, variant_dir))}
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        regs = {}
        for label, mod in arms.items():
            folder = os.path.join(DUMP, f"{n}_{case}_{label.split()[0]}_{len(label)}")
            os.environ["FLYDSL_DUMP_DIR"] = folder
            mod.run(**task.kernel_call(case))  # compiles the arm alone: the folder gets its ISA only
            torch.cuda.synchronize()
            os.environ["FLYDSL_DUMP_DIR"] = folder + "_rest"
            acc = kb.accuracy(task, mod.run, case)
            print(case, label, acc, flush=True)
            assert acc["out"]["snr_db"] >= 80.0, (case, label, acc)  # the delivered kernels read 89-93 dB or equal
            regs[label] = isa_regs(folder)
            v, s = regs[label]
            if v is not None:  # no ISA dump (a compile served from a cache): no register reading
                points.append(kb.value({**place, "arm": label}, [float(v)], what=f"vgpr_count ({label}; spills {s})",
                                   unit="vgpr", line=311))
        run_arms = {label: mod.run for label, mod in arms.items()}
        if m == control_m:
            run_arms[base_label + " (control copy)"] = arms[base_label].run
        times = kb.time_kernels(task, case, run_arms)
        points.append(kb.point({**place, "regs_base": regs[base_label], "regs_hint": regs[hint_label]},
                               times[base_label], times[hint_label], labels=(base_label, hint_label),
                               claim="a", original=False, line=311))
        if m == control_m:
            points.append(kb.point(place, times[base_label], times[base_label + " (control copy)"],
                                   labels=(base_label, base_label + " (control copy)"), control=True, line=311))


def run():
    points = []
    shape(points, 28672, 512, N28672, "n28672_wpe3", [2048, 4096],
          "persistent loop at its own tier (waves_per_eu 2)", "same loop, waves_per_eu hint 3", control_m=2048)
    shape(points, 2304, 1536, N2304, "n2304_wpe5", [893, 2732],
          "tile at its own tier (no hint)", "same tile, waves_per_eu hint 5", control_m=None)
    return {"points": points, "finding": "see verdict: waves_per_eu hint one tier above the loop's registers"}

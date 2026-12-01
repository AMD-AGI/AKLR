"""gemm/mainloop.md §7, line 323 (E35, E47):
"Two loop bodies in one launch can spill at the seam. In a persistent bf16 kernel (N=28672, K=512, m=2048) the lane
values a tail body derived from the thread id were computed before the head loop and kept live across it: 256
VGPRs, 13 spilled. Building the tail body after the head loop, from an opaque copy of the thread id, gave 238
VGPRs, no spill, and 5.7% at that m. The copy is what counts (E47): built after the head loop without it, the tail
body still compiled to 256 VGPRs and 13 spills; with the copy, before or after the head loop, 238 and none."

Arms: the delivered gemm_n28672_k512 kernel (tail body built after the head loop from an inline-asm v_mov_b32 copy
of tid) and its copy n28672_tid_plain/ that differs in one statement: the tail body is built after the head loop
from tid itself (E47's "without the copy"). VGPR and spill counts from the final ISA FlyDSL dumps.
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

META = {"order": "gemm__mainloop__08_7_occupancy_and_allocation_knobs", "page": "gemm/mainloop.md", "statements": [323]}
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n28672_k512/1bb4b87c023603b1.json"
COPY, PLAIN = "tail body from an opaque tid copy", "tail body from tid"


def isa_regs(folder):
    for path in glob.glob(folder + "/**/*final_isa*", recursive=True):
        text = open(path, errors="ignore").read()
        v = re.findall(r"\.vgpr_count:\s+(\d+)", text)
        s = re.findall(r"\.vgpr_spill_count:\s+(\d+)", text)
        if v:
            return int(v[0]), int(s[0]) if s else 0
    return None, None


def run():
    points = []
    places = [512, 1024, 2048, 3072, 4096]
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 28672, "k": 512}, workloads=[{"m": m} for m in places]))
    arms = {COPY: kb.load_impl(IMPL), PLAIN: kb.load_dir(os.path.join(HERE, "n28672_tid_plain"))}
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 28672, "k": 512, "m": m}
        regs = {}
        for label, mod in arms.items():
            folder = os.path.join(DUMP, f"{case}_{label.replace(' ', '_')}")
            os.environ["FLYDSL_DUMP_DIR"] = folder
            mod.run(**task.kernel_call(case))  # compiles the arm alone: the folder gets its ISA only
            torch.cuda.synchronize()
            os.environ["FLYDSL_DUMP_DIR"] = folder + "_rest"
            acc = kb.accuracy(task, mod.run, case)
            print(case, label, acc, flush=True)
            # bound: 80 dB SNR (the delivered kernel reads 92.9 dB or bit-equal at these cases)
            assert acc["out"]["snr_db"] >= 80.0, (case, label, acc)
            regs[label] = isa_regs(folder)
            v, s = regs[label]
            if v is not None:  # no ISA dump (a compile served from a cache): no register reading
                points.append(kb.value({**place, "arm": label}, [float(v)], what=f"vgpr_count ({label}; spills {s})",
                                   unit="vgpr", claimed=238.0 if label == COPY and m == 2048 else
                                   (256.0 if m == 2048 else None), original=m == 2048, line=323))
        same_code = regs[COPY] == regs[PLAIN]
        run_arms = {COPY: arms[COPY].run, PLAIN: arms[PLAIN].run}
        if m == 2048:
            run_arms[COPY + " (control copy)"] = arms[COPY].run
        times = kb.time_kernels(task, case, run_arms)
        # the statement claims the copy wins at m=2048; where both arms compile to the same registers it says nothing
        points.append(kb.point({**place, "regs_copy": regs[COPY], "regs_plain": regs[PLAIN]}, times[COPY], times[PLAIN],
                               labels=(COPY, PLAIN), claim="a" if m == 2048 else None, original=m == 2048,
                               line=323, same_registers=same_code))
        if m == 2048:
            points.append(kb.point(place, times[COPY], times[COPY + " (control copy)"],
                                   labels=(COPY, COPY + " (control copy)"), control=True, line=323))
    return {"points": points, "finding": "see verdict: opaque tid copy vs plain tid for the tail body"}

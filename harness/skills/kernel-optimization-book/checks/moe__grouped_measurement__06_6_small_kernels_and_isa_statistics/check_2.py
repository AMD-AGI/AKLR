"""moe/grouped_measurement.md §6, lines 156 (E17) and 159 (E18):
156 "Split ISA dumps per kernel. A module's ISA dump holds all of its kernels back to back. ... Cut at the
     `.amdhsa_kernel` and label lines first."
159 "Count over a steady-state window. Boundary-body variants copy the tile body in the binary while each execution
     runs one copy. A wgrad with four boundary variants read 6.6 instructions per MFMA over the whole main-loop region
     and 3.2 inside an MFMA steady-state window; its NT sibling read 4.1 and 3.4."

Static ISA statistics, no timing. The original kernels (Turbo fork MXFP4 grouped GEMM with preshuffle, MXFP8 grouped
wgrad/NT) are not on this machine. Here: (1) a delivered FlyDSL fused-MoE kernel whose one @flyc.jit launches two
@flyc.kernel is compiled with FLYDSL_DEBUG_DUMP_ASM=1 (cache off) and its final_isa dump is split at labels and
`.amdhsa_kernel`: how many kernels one dump holds, and how many stores the first kernel would lend to the second if the
dump were read as one; (2) per kernel, instructions per MFMA over the whole kernel against inside the window
mfma[8..40] (E18's window), and how many distinct copies of the MFMA body the binary holds.
"""
import os
import re
import sys
import tempfile
from pathlib import Path

DUMP = Path(tempfile.mkdtemp(prefix="kb_isa_"))
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = str(DUMP)
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_measurement__06_6_small_kernels_and_isa_statistics",
        "page": "moe/grouped_measurement.md", "statements": [156, 159]}

IMPL = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/"
        "fused_moe_shuffled_16x16_model_dim6144_n_experts65_topk9_inter_dim2048/d0d05b32522e5cb2.json")

LABEL = re.compile(r"^([A-Za-z_.$][\w.$]*):")
INSTR = re.compile(r"^\s+([sv]_|buffer_|global_|ds_|flat_|scratch_)\w*")
MFMA = re.compile(r"^\s+v_mfma\w*")
STORE = re.compile(r"^\s+(global_store|buffer_store|flat_store)\w*")


def split_kernels(text):
    """Cut at each kernel's entry label (a label later named by an .amdhsa_kernel directive); the code of a kernel
    runs from its label to the next .section/.amdhsa_kernel."""
    lines = text.splitlines()
    names = re.findall(r"^\s*\.amdhsa_kernel\s+(\S+)", text, re.M)
    kernels, current = {}, None
    for line in lines:
        m = LABEL.match(line)
        if m and m.group(1) in names:
            current = m.group(1)
            kernels[current] = []
            continue
        if current and (line.strip().startswith(".section") or line.strip().startswith(".amdhsa_kernel")):
            current = None
        if current:
            kernels[current].append(line)
    return names, kernels


def stats(body):
    ins = [l for l in body if INSTR.match(l) or MFMA.match(l)]
    mfma_idx = [i for i, l in enumerate(ins) if MFMA.match(l)]
    out = {"instructions": len(ins), "mfma": len(mfma_idx), "stores": sum(bool(STORE.match(l)) for l in ins)}
    if len(mfma_idx) > 40:
        window = ins[mfma_idx[8]:mfma_idx[40]]
        out["window_per_mfma"] = len(window) / 32
    if mfma_idx:
        out["whole_per_mfma"] = len(ins) / len(mfma_idx)
    # basic blocks holding MFMAs, and how many of them repeat another block's MFMA sequence (copies of a body)
    blocks, cur = [], []
    for l in body:
        if l.startswith(".LBB") or l.startswith("; %bb"):
            blocks.append(cur)
            cur = []
        elif MFMA.match(l):
            cur.append(l.split()[0])
    blocks.append(cur)
    seqs = [tuple(b) for b in blocks if b]
    out["mfma_blocks"] = len(seqs)
    out["mfma_blocks_repeated"] = len(seqs) - len(set(seqs))
    return out


HIP_TWO = """#include <hip/hip_runtime.h>
__global__ void preshuffle(float* o, const float* i){ int t=threadIdx.x+blockIdx.x*256; o[t]=i[t^1]; }
__global__ void gemm_like(float* o, const float* a){ int t=threadIdx.x; float x=0; for(int k=0;k<64;k++) x+=a[t+k*256]; o[t]=x; }
"""


def hip_module_dump():
    """One hipcc module with two kernels compiled to one .s: how many kernels that one dump holds."""
    import subprocess
    work = Path(tempfile.mkdtemp(prefix="kb_hip_"))
    (work / "two.hip").write_text(HIP_TWO)
    subprocess.run(["/opt/rocm/bin/hipcc", "--offload-arch=gfx950", "--cuda-device-only", "-S", "-O3",
                    str(work / "two.hip"), "-o", str(work / "two.s")], check=True, capture_output=True)
    return (work / "two.s").read_text()


def run():
    schema = kb.registry().parse_schema(Path(IMPL).read_bytes(), IMPL)
    task = kb.Task(kb.schema_text(IMPL, workloads=[{"n_tokens": 64}]))
    kernel = kb.load_impl(IMPL)
    case = task.cases[0]
    acc = kb.accuracy(task, kernel.run, case)
    dumps = sorted(DUMP.rglob("*final_isa*.s"))
    points, notes = [], []
    for path in dumps:
        names, kernels = split_kernels(path.read_text())
        place = {"op": "isa_dump", "kernel": "flydsl fused_moe d0d05b32", "dump": path.parent.name}
        points.append(kb.value(place, [float(len(names))], what="kernels in one final_isa dump", unit="count",
                               line=156))
        for name, body in kernels.items():
            s = stats(body)
            notes.append(f"{path.parent.name}/{name}: {s}")
            kplace = {**place, "function": name}
            points.append(kb.value({**kplace, "count": "stores"}, [float(s["stores"])], what="stores in the kernel's own code",
                                   unit="count", line=156))
            if "whole_per_mfma" in s:
                points.append(kb.value({**kplace, "count": "whole"}, [s["whole_per_mfma"]],
                                       what="instructions per MFMA, whole kernel", unit="ratio", line=159))
            if "window_per_mfma" in s:
                points.append(kb.value({**kplace, "count": "window"}, [s["window_per_mfma"]],
                                       what="instructions per MFMA, window mfma[8..40]", unit="ratio", line=159))
    names, kernels = split_kernels(hip_module_dump())
    points.append(kb.value({"op": "isa_dump", "kernel": "hipcc module of two __global__ kernels", "dump": "two.s"},
                           [float(len(names))], what="kernels in one hipcc -S dump", claimed=2.0, unit="count", line=156))
    for name, body in kernels.items():
        notes.append(f"hipcc two.s/{name}: {stats(body)}")
    return {"points": points, "finding": f"accuracy {acc}; {len(dumps)} dumps; " + " | ".join(notes)}

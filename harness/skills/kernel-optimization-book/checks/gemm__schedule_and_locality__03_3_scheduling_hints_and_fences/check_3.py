"""gemm/schedule_and_locality.md line 194 (unmarked, no evidence):
"A count mismatch is never reported. `sched_group_barrier` groups are filled greedily in program order. For 4
independent MFMAs and 4 global loads: with no hints the order is `L L L L M M M M`; `(mfma 1, vmem 1) x 4` gives
`M L M L M L M L`; `(mfma 1, vmem 3) x 4` front-loads the loads: `M L L L M L M M`; `(mfma 1, vmem 2) x 2` gives
`M L L M L L M M`: the groups pin the head and the leftover MFMAs follow; the compiler prints no warning in any case."

No timing: the scheduled ISA of sgb/k.cpp (4 independent v_mfma_f32_16x16x4_f32 on kernel arguments, 4 independent
global_load_dwordx4 whose results are only summed after the hints), compiled by this stack's hipcc for gfx950 with
each hint table, read as the order of global_load (L) and v_mfma (M). One value per table: 1 when the order is the
one the page gives, 0 otherwise; the order itself and the compiler's warnings ride along.
"""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [194]}
SRC = Path(__file__).resolve().parent / "sgb" / "k.cpp"
G = "__builtin_amdgcn_sched_group_barrier"
MFMA, VMEM_READ = 0x008, 0x020


def table(*groups):
    return "".join(f"{G}({mask},{size},0);" for mask, size in groups)


CASES = {  # name: (hints, the order the page gives)
    "no hints": ("", "LLLLMMMM"),
    "no hints, again (control)": ("", "LLLLMMMM"),
    "(mfma 1, vmem 1) x 4": (table(*[(MFMA, 1), (VMEM_READ, 1)] * 4), "MLMLMLML"),
    "(mfma 1, vmem 3) x 4": (table(*[(MFMA, 1), (VMEM_READ, 3)] * 4), "MLLLMLMM"),
    "(mfma 1, vmem 2) x 2": (table(*[(MFMA, 1), (VMEM_READ, 2)] * 2), "MLLMLLMM"),
}


def order(hints):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "k.s"
        proc = subprocess.run(["/opt/rocm/bin/hipcc", "--offload-arch=gfx950", "--cuda-device-only", "-S", "-O3",
                               f"-DHINTS={hints}", str(SRC), "-o", str(out)], capture_output=True, text=True)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        isa = out.read_text()
    warnings = [l for l in proc.stderr.splitlines() if "warning" in l and "hip-link" not in l]
    seq = "".join("L" if m.group(1).startswith("global_load") else "M"
                  for m in re.finditer(r"^\s+(global_load\w*|v_mfma\w*)", isa, re.M))
    return seq, warnings


def run():
    points, found = [], {}
    for name, (hints, book) in CASES.items():
        seq, warnings = order(hints)
        found[name] = seq
        points.append(kb.value({"op": "sched_group_barrier", "table": name, "mfma": 4, "global_loads": 4},
                               [1.0 if seq == book else 0.0], what="scheduled order equals the page's",
                               claimed=1.0, unit="bool", line=194, order=seq, page_order=book,
                               compiler_warnings=len(warnings), warning_text=warnings[:3]))
        points.append(kb.value({"op": "sched_group_barrier", "table": name, "mfma": 4, "global_loads": 4},
                               [float(len(warnings))], what="compiler warnings", claimed=None, unit="count",
                               line=194))
    return {"points": points, "finding": "; ".join(f"{k}: {v}" for k, v in found.items())}

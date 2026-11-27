"""gemm/datapath.md section 3, line 108 (no evidence cited): "Declare 16-byte alignment on a 16-byte LDS read where
LLVM cannot prove it; otherwise the read splits into ds_read2_b32 or ds_read2_b64 and conflicts more."

The ISA half, compile only (no GPU): load16.ll holds one <4 x i32> LDS load at align 1, 4, 8 and 16; ROCm's clang
compiles it for gfx950 and we count the ds_read instructions of each kernel. The timing half (a split read is slower
at the same addresses) is check_1.py's line-108 points.
"""
import glob
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__datapath__03_3_bank_conflicts_compute_the_floor_then_", "page": "gemm/datapath.md",
        "statements": [108]}
HERE = Path(__file__).resolve().parent


def clang():
    found = sorted(glob.glob("/opt/venv/lib/python3*/site-packages/_rocm_sdk_core/lib/llvm/bin/clang"))
    for c in found + ["/opt/rocm/llvm/bin/clang"]:
        if Path(c).exists():
            return c
    raise FileNotFoundError("ROCm clang")


def run():
    asm = subprocess.run([clang(), "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx950", "-O3", "-S",
                          str(HERE / "load16.ll"), "-o", "-"], check=True, capture_output=True, text=True).stdout
    kernels, cur = {}, None
    for line in asm.splitlines():
        m = re.match(r"^(k\d+):", line)
        if m:
            cur = m.group(1)
        elif cur and line.strip().startswith("ds_read"):
            kernels.setdefault(cur, []).append(line.split()[0])
    points = []
    for align in (1, 4, 8, 16):
        ins = kernels.get(f"k{align}", [])
        print(align, ins)
        for kind in ("ds_read_b128", "ds_read2_b64", "ds_read2_b32"):
            points.append(kb.value({"op": "llvm_isa", "arch": "gfx950", "load": "<4 x i32> addrspace(3)",
                                    "align": align, "instr": kind}, [float(ins.count(kind))],
                                   what=f"{kind} instructions emitted for one 16-byte LDS load at align {align}",
                                   claimed=None, unit="instructions", line=108))
    return {"points": points, "finding": "; ".join(f"align {a}: {' + '.join(kernels.get(f'k{a}', []))}"
                                                   for a in (1, 4, 8, 16))}

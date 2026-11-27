"""gemm/correctness.md section 5 "LDS placement and DMA", line 171 (no evidence cited):

  171: "Separate LDS buffers are laid out by the backend, not in declaration order. An arm that stops using one lets
        the others be re-packed, so read `group_segment_fixed_size` before interpreting an LDS-placement result.
        A pool addressed as one base plus immediates must be one allocation."

Probe (lds_layout.hip, hipcc / LLVM AMDGPU backend for gfx950): three static __shared__ buffers declared A, B, C of
sizes SA, SB, SC; the kernel writes each buffer's LDS byte address. Arms: all three used, or B unused (USE_B=0).
Read: each buffer's address against its declaration-order offset (A 0, B SA, C SA+SB), and the code object's
.group_segment_fixed_size. One launch per variant; deterministic, the three runs are the repeats.
FlyDSL kernels go through the same LLVM backend but may allocate their own pool; that path is not probed here.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "gemm__correctness__05_5_lds_placement_and_dma", "page": "gemm/correctness.md", "statements": [171]}
HERE = Path(__file__).resolve().parent
LLVM = "/opt/rocm/llvm/bin/"
SIZES = [(1024, 8192, 2048), (8192, 1024, 2048), (2048, 2048, 2048), (16, 8192, 16), (4096, 16, 4096)]


def segment_size(hsaco: Path) -> int:
    co = hsaco.with_suffix(".co")
    subprocess.run([LLVM + "clang-offload-bundler", "--unbundle", "--type=o", f"--input={hsaco}",
                    "--targets=hipv4-amdgcn-amd-amdhsa--gfx950", f"--output={co}"], check=True)
    notes = subprocess.run([LLVM + "llvm-readelf", "--notes", str(co)], capture_output=True, text=True).stdout
    return int(notes.split(".group_segment_fixed_size:")[1].split()[0])


def run():
    points = []
    out = torch.zeros(4, dtype=torch.int32, device="cuda")
    for sa, sb, sc in SIZES:
        for use_b in (1, 0):
            mod = Module(HERE / "lds_layout.hip", defines=(f"SA={sa}", f"SB={sb}", f"SC={sc}", f"USE_B={use_b}"))
            out.fill_(-7)
            with kb.card():
                mod.launcher("layout", 1, 64, out)()
                torch.cuda.synchronize()
            a, b, c, chk = out.cpu().tolist()
            assert chk == 12, chk
            place = {"op": "lds_layout_probe", "arch": "gfx950", "compiler": "hipcc", "sizes_abc": f"{sa},{sb},{sc}",
                     "b_used": bool(use_b)}
            decl = {"A": 0, "B": sa, "C": sa + sb}
            for name, addr in (("A", a), ("B", b), ("C", c)):
                if name == "B" and not use_b:
                    continue
                points.append(kb.value(place, [float(addr)], unit="B", line=171,
                                       what=f"LDS address of {name} (declaration order would put it at {decl[name]})",
                                       claimed=float(decl[name]) or None))
            points.append(kb.value(place, [float(segment_size(mod.hsaco))], unit="B", line=171,
                                   what="group_segment_fixed_size", claimed=float(sa + sc + (sb if use_b else 0))))
    return {"points": points, "finding": "where LLVM puts three separate __shared__ buffers, with and without one"}

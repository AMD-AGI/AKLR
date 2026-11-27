"""gemm/correctness.md line 179, section "6. Bounds", evidence E33:

"A bf16, int8 or fp8 MFMA ignores EXEC. With EXEC set by inline asm to lanes 0-31, 32-63, lane 0 only, or none,
`v_mfma_f32_16x16x32_bf16` writes full results in all 64 lanes, while a `v_mov` in the same asm block is masked as
expected; `v_mfma_f32_32x32x16_bf16`, `v_mfma_i32_16x16x64_i8` and fp8 `v_mfma_f32_16x16x128_f8f6f4` did the same
(field, E33). A divergent `if tid < 32:` around an MFMA therefore overwrites the accumulators of the "inactive"
lanes; [...] The F32-input MFMAs neither ignore EXEC nor mask cleanly."

The probe is the one written for attention/mfma_layout.md line 71 (same statement, evidence E4), copied here so
this check stands on its own folder; only META and the line numbers differ.
Not a timing: a semantic probe. mfma_exec.hip (beside this file) is built with hipcc for gfx950 and run with the card
held (kb.take_gpu + kb.quiet). One wave sets EXEC inside an asm block, issues one MFMA with A = B = 1, C = 0 and its
destination preset to a sentinel, and a v_mov_b32 whose destination is preset to another sentinel; after EXEC is
restored every lane stores its registers. "Full" = the sum over all K, i.e. every lane's operands contributed
(16x16x32 bf16/f16: 32; 32x32x16 bf16: 16; 16x16x64 i8: 64; fp8 16x16x128: 128; fp8 32x32x64: 64; f32 16x16x4: 4;
f32 32x32x2: 2). Last probe: no asm, the HIP builtin under a divergent `if` (what the compiler makes of it).
The program is run READS times; each count is one reading.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__06_6_bounds", "page": "gemm/correctness.md", "statements": [179]}
HERE = Path(__file__).resolve().parent
READS = 3
ORIGINAL = "v_mfma_f32_16x16x32_bf16"


def _f32_input(insn: str) -> bool:
    return "x4_f32" in insn or "x2_f32" in insn


def _build(folder: str) -> str:
    hipcc = shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
    exe = os.path.join(folder, "probe")
    subprocess.run([hipcc, "-O2", "--offload-arch=gfx950", "-w", str(HERE / "mfma_exec.hip"), "-o", exe],
                   check=True, capture_output=True, text=True)
    return exe


def run():
    folder = tempfile.mkdtemp(prefix="mfma_exec_")
    exe = _build(folder)
    kb.take_gpu()
    reads = []
    for _ in range(READS):
        with kb.quiet():
            done = subprocess.run([exe], check=True, capture_output=True, text=True)
        reads.append([json.loads(line) for line in done.stdout.splitlines() if line.startswith("{")])
    shutil.rmtree(folder, ignore_errors=True)
    rows = {}
    for read in reads:
        for row in read:
            rows.setdefault((row["insn"], row["mask"]), []).append(row)
    points = []
    for (insn, mask), got in rows.items():
        f32 = _f32_input(insn)
        compiled = insn.startswith("HIP builtin")
        place = {"op": "mfma_exec", "insn": insn, "exec": mask, "active_lanes": got[0]["active"]}
        original = insn == ORIGINAL and mask in ("all", "0x1", "low32", "0xFFFF0000FFFF0000", "0")
        # the statement: 16/8-bit asm forms write 64 lanes and the full sum in every element whatever EXEC holds;
        # F32-input forms do not; no claim for the compiled `if`
        claim_lanes = None if (f32 or compiled) else 64
        claim_full = None if (f32 or compiled) else got[0]["elements"]
        points.append(kb.value(place, [g["lanes_written"] for g in got], what="lanes the MFMA wrote (of 64)",
                               claimed=claim_lanes, unit="lanes", tolerance_pct=0.0, original=original, line=179))
        points.append(kb.value(place, [g["elements_full"] for g in got],
                               what=f"elements equal to the full-K sum (of {got[0]['elements']})",
                               claimed=claim_full, unit="elements", tolerance_pct=0.0, original=original, line=179))
        points.append(kb.value(place, [g["masked_lanes_written"] for g in got],
                               what="masked-off lanes the MFMA wrote", unit="lanes", original=original, line=179))
        if insn == ORIGINAL:
            points.append(kb.value(place, [g["mov_lanes"] for g in got], what="lanes v_mov_b32 wrote",
                                   claimed=got[0]["active"] or None, unit="lanes", tolerance_pct=0.0,
                                   original=original, line=179))
    # control: the original instruction at EXEC = all, read twice under two labels (the ruler's floor: exact counts)
    ctl = rows[(ORIGINAL, "all")]
    points.append(kb.value({"op": "mfma_exec", "insn": ORIGINAL, "exec": "all", "copy": "control"},
                           [g["lanes_written"] for g in ctl], what="lanes the MFMA wrote (of 64)", claimed=64,
                           unit="lanes", tolerance_pct=0.0, control=True, line=179))
    sixteen = [k for k in rows if not (k[0].startswith("HIP") or _f32_input(k[0]))]
    ignores = all(all(g["lanes_written"] == 64 and g["elements_full"] == g["elements"] for g in rows[k])
                  for k in sixteen)
    return {"points": points,
            "finding": ("every bf16/f16/i8/fp8 asm MFMA probed wrote all 64 lanes with the full-K sum under every EXEC "
                        "mask incl. 0 " if ignores else "some bf16/f16/i8/fp8 MFMA honoured EXEC ")
                       + "; v_mov_b32 honoured EXEC; F32 MFMAs honour EXEC partially (partial sums, still write "
                         "masked lanes of an active row/column group)"}

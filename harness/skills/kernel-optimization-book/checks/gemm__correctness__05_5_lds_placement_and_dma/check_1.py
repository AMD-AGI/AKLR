"""gemm/correctness.md section 5 "LDS placement and DMA", lines 164 and 165 (evidence E11, E12 on line 165).

  164: "An LDS-DMA `M0` base must never go negative."
  165: "(field, E11) A ring that pre-decremented one slot's base by a K step (so one immediate could serve both the
        global and LDS address) rotated that role onto the slot at LDS offset 0. Wave 0's `M0` underflowed and its
        writes were dropped - not wrapped - so the result was deterministic ...: exactly one tile index wrong
        (55.5 -> 14.8 dB), or, with a static rotation, rows 0-31 of every tile wrong (field, E12)."

E11/E12's MXFP4 training GEMMs (Primus-Turbo) are not on this machine. The mechanism is a general relation of the
LDS DMA, measured here with m0_probe.hip: the whole 160 KiB of LDS as one array pre-filled with -1 (so a write that
wraps anywhere in LDS is seen), source = arange + 1.
  single: one wave, M0 = M0V, voffset lane*16, immediate OFF. Read: LDS bytes written anywhere, where lane 0
          landed, and of the 256 dwords the 32-bit sum M0+imm names, how many hold the right source.
  ring:   4 waves, wave w's 1 KiB window at SLOT*4096 + w*1024, M0 = window - SKEW, immediate SKEW, global voffset
          pre-decremented by SKEW (E11's skewed role). SLOT=0 puts wave 0's M0 at -SKEW; SLOT=1 keeps all >= 0.
          Read: per wave, the dwords of its window that hold the right source, and LDS bytes written outside.
Each reading is deterministic (one launch); the three runs are the repeats.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "gemm__correctness__05_5_lds_placement_and_dma", "page": "gemm/correctness.md",
        "statements": [164, 165]}
HERE = Path(__file__).resolve().parent
NLDS = 160 * 1024 // 4

# (M0, immediate): sums that land inside LDS, with M0 itself negative or not
SINGLE = [(0, 0), (1024, 0), (-1024, 2048), (-16, 1024), (-4, 4), (-1024, 0), (160 * 1024 - 512, 0)]


def launch(defines, name, grid_block, src, out):
    mod = Module(HERE / "m0_probe.hip", defines=defines)
    with kb.card():
        mod.launcher(name, 1, grid_block, src, out)()
        torch.cuda.synchronize()
    return out.cpu()


def run():
    points = []
    src = torch.arange(1, (1 << 18) + 1, dtype=torch.int32, device="cuda")
    out = torch.zeros(NLDS, dtype=torch.int32, device="cuda")
    for m0, off in SINGLE:
        o = launch((f"M0V={m0}", f"OFF={off}"), "single", 256, src, out)
        written = (o != -1).nonzero().flatten()
        landed = int(written[0]) * 4 if len(written) else -1
        lo = (m0 + off) // 4
        n = max(0, min(256, NLDS - lo)) if lo >= 0 else 0
        right = int(((o[lo:lo + n] - 1) == torch.arange(0, n)).sum()) if n else 0
        place = {"op": "lds_dma_m0_probe", "arch": "gfx950", "kernel": "single wave", "m0": m0, "imm": off}
        neg = m0 < 0
        points.append(kb.value(place, [float(len(written) * 4)], unit="B", line=164,
                               what="LDS bytes written anywhere in the 160 KiB (1024 = the whole DMA)",
                               claimed=None if neg else float(min(1024, 4 * n))))
        points.append(kb.value(place, [float(landed)], unit="B", line=164,
                               what="LDS byte lane 0 landed at (-1 = nowhere in LDS)",
                               claimed=None if neg or m0 + off == 0 else float(m0 + off)))
        points.append(kb.value(place, [float(right)], unit="dwords", line=164,
                               what="dwords at LDS M0+imm holding the right source (of those inside LDS)",
                               claimed=None if neg else float(n)))
    for skew in (1024, 16):
        for slot in (0, 1):
            o = launch((f"SKEW={skew}", f"SLOT={slot}"), "ring", 256, src, out)
            inside = torch.zeros(NLDS, dtype=torch.bool)
            for w in range(4):
                lo = (slot * 4096 + w * 1024) // 4
                inside[lo:lo + 256] = True
                right = int(((o[lo:lo + 256] - 1) == torch.arange(w * 256, w * 256 + 256)).sum())
                place = {"op": "lds_dma_m0_probe", "arch": "gfx950", "kernel": "4-wave ring slot", "skew": skew,
                         "slot": slot, "wave": w}
                m0 = slot * 4096 + w * 1024 - skew
                points.append(kb.value(place, [float(right)], unit="dwords", line=165,
                                       what=f"dwords of this wave's 1 KiB window right (M0 = {m0})",
                                       claimed=None if m0 < 0 else 256.0))
            stray = int(((o != -1) & ~inside).sum()) * 4
            place = {"op": "lds_dma_m0_probe", "arch": "gfx950", "kernel": "4-wave ring slot", "skew": skew,
                     "slot": slot, "wave": "all"}
            points.append(kb.value(place, [float(stray)], unit="B", line=165,
                                   what="LDS bytes written outside the four windows (a wrap would show here)"))
    return {"points": points,
            "finding": "whether an LDS DMA with a negative M0 lands, wraps or is dropped, alone and in a 4-wave ring"}

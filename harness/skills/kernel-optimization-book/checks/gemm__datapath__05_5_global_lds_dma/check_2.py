"""gemm/datapath.md section 5 "Global -> LDS DMA", lines 183 and 190 (no evidence cited):

  183: "The M0 base of an LDS DMA must never go negative; see `correctness.md` §5."
  190: "... The immediate applies to the memory address too, so pre-subtract it from the global voffset, which must
        stay >= 0."

Probe (lds_dma_sign.hip): one wave, one `buffer_load_dwordx4 ... offen offset:OFF lds`, M0 = M0V, voffset =
lane*16 - VSUB, source = arange + 1 (a 0 in LDS = the load returned zero, out of range), LDS pre-filled with -1.
Read: the LDS byte where lane 0's 16 B landed (-1 if nowhere in the 64 KiB) and what it holds (source byte offset,
-4 if zero was returned).
  - M0 = -1024, imm 2048: a 32-bit sum would land at 1024. The rule says this is wrong.
  - voffset = lane*16 - 1024, imm 1024: a 32-bit sum reads source byte 0. The rule says voffset < 0 is wrong.
  - the same with num_records = 1024 B (exactly the bytes read).
Controls: the same sums with non-negative parts (M0 = 1024 imm 0; voffset = lane*16 imm 0).
No timing: these are placement readings, one launch each.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "gemm__datapath__05_5_global_lds_dma", "page": "gemm/datapath.md", "statements": [183, 190]}
HERE = Path(__file__).resolve().parent

# (M0, VSUB, OFF, statement line, what is negative)
CASES = [(1024, 0, 0, 183, "none (M0 1024, imm 0)"), (-1024, 0, 2048, 183, "M0 = -1024, imm 2048"),
         (0, 0, 0, 190, "none (voffset lane*16, imm 0)"), (0, 1024, 1024, 190, "voffset lane*16 - 1024, imm 1024"),
         (0, 16, 16, 190, "voffset lane*16 - 16, imm 16"),
         (0, 1024, 1024, 190, "voffset lane*16 - 1024, imm 1024, num_records 1024 B")]


def run():
    points = []
    src = torch.arange(1, (1 << 18) + 1, dtype=torch.int32, device="cuda")
    out = torch.zeros(16384, dtype=torch.int32, device="cuda")
    for m0, vsub, off, line, neg in CASES:
        nrec = 1024 if "num_records" in neg else 1 << 20
        mod = Module(HERE / "lds_dma_sign.hip", defines=(f"M0V={m0}", f"VSUB={vsub}", f"OFF={off}", f"NREC={nrec}"))
        with kb.card():
            mod.launcher("sign_probe", 1, 64, src, out)()
            torch.cuda.synchronize()
        o = out.cpu()
        written = (o != -1).nonzero().flatten()
        landed = int(written[0]) * 4 if len(written) else -1
        held = (int(o[written[0]]) - 1) * 4 if len(written) else -1
        n_bytes = len(written) * 4
        place = {"op": "lds_dma_sign_probe", "arch": "gfx950", "m0": m0, "voffset_sub": vsub, "imm": off,
                 "num_records": nrec}
        # dwords of the 1 KiB the 32-bit sums name (LDS m0+off.., source -vsub+off..) that hold the right source dword
        lo, s0 = (m0 + off) // 4, (off - vsub) // 4
        right = int(((o[lo:lo + 256] - 1) == torch.arange(s0, s0 + 256)).sum()) if 0 <= lo < 16384 - 256 else 0
        ok_lds, ok_src = m0 + off, -vsub + off   # what a 32-bit sum of the parts would give
        points.append(kb.value(place, [float(landed)], what=f"LDS byte lane 0 landed at; negative part: {neg}",
                               claimed=float(ok_lds) if ok_lds else None, unit="B", line=line))
        points.append(kb.value(place, [float(held)],
                               what=f"source byte lane 0 holds (-4 = zero returned); negative part: {neg}",
                               claimed=float(ok_src) if ok_src else None, unit="B", line=line))
        points.append(kb.value(place, [float(n_bytes)], what=f"LDS bytes written; negative part: {neg}",
                               claimed=1024.0, unit="B", line=line))
        points.append(kb.value(place, [float(right)],
                               what=f"of 256 dwords, those holding what the 32-bit sums name; negative part: {neg}",
                               claimed=256.0, unit="dwords", line=line))
    return {"points": points, "finding": "where an LDS DMA lands and what it reads with a negative M0 or voffset"}

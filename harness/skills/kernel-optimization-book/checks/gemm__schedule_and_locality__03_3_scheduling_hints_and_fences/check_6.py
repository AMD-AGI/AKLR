"""gemm/schedule_and_locality.md lines 167 (E14) and 169 (E15, E16, E17), measured on a kernel of this machine:
167: "Relaxing such a fence from `0` to `0x001` in a grouped MXFP4 GEMM's epilogue: VGPR 476 -> 512, spills 0 -> 30 -
VALU intermediates hoisted across the fence."
169: "`0x004 | 0x008 | 0x080` (SALU, MFMA, DS may cross; VALU and VMEM pinned) in the same epilogue: no spills,
unchanged VGPR, `s_nop` 79 -> 53. That makes it safe, not faster: ... on a dense MXFP4 GEMM's fused dGELU epilogue
any relaxation was 2.3% slower. Race the mask on the current code whenever the region changes."

E14-E17's kernels (a grouped MXFP4 dgrad with fused dGLU + MXFP4 quantization, Turbo's dense MXFP4 dgrad) are not
on this machine. The relation (an epilogue fence relaxed to 0x001 / 0x08C: registers, spills, s_nop, time) is
measured on the one delivered bf16 GEMM here whose fully unrolled epilogue ends each C pass with sched_barrier(0):
gemm_n3072_k512 (fa4e12923a15c59a; 256x256 tile, 8 waves, C staged through LDS in passes). Its epilogue is light
(bf16 cast, LDS round trip, stores): no fused activation or quantization.
Register facts from isa.py (fresh process, FlyDSL ISA dump, cache off, one call on zero tensors); isa_md5 hashes the
instruction stream, so equal hashes mean the relaxed mask changed no instruction.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb
import common as c
import isa

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [167, 169]}
MS = (2048, 8192, 35107, 104093)
ARMS = {"n3072_delivered": "epilogue pass fence sched_barrier(0)",
        "n3072_epi_0x001": "epilogue pass fence 0x001 (non-memory incl. VALU may cross)",
        "n3072_epi_0x08C": "epilogue pass fence 0x08C (SALU, MFMA, DS may cross)"}


def run():
    points, notes = [], []
    mods = {a: c.variant(a) for a in ARMS}
    t = c.task(c.IMPLS + "gemm_n3072_k512/fa4e12923a15c59a.json", 3072, 512, list(MS))
    for case in t.cases:
        m = int(kb._case_axes(case)["m"])
        place = {"op": "gemm", "n": 3072, "k": 512, "m": m, "kernel": "gemm_n3072_k512 8-wave, C in LDS passes"}
        regs = {}
        for a in ARMS:
            try:
                regs[a] = isa.facts(HERE / "variants" / a, m, 3072, 512)
            except Exception as e:
                regs[a] = {"error": str(e)[-300:]}
            notes.append(f"m={m} {a}: {json.dumps(regs[a])}")
            for key, what in (("vgpr_count", "vgpr_count"), ("vgpr_spill_count", "vgpr_spill_count"),
                              ("s_nop", "s_nop count")):
                if key in regs[a]:
                    points.append(kb.value({**place, "arm": ARMS[a]}, [float(regs[a][key])], what=what,
                                           claimed=None, unit="count", line=167 if a.endswith("0x001") else 169))
        if all("isa_md5" in regs[a] for a in ARMS):
            same = float(len({regs[a]["isa_md5"] for a in ARMS}) == 1)
            points.append(kb.value(place, [same], what="ISA identical across the three masks", claimed=None, unit="bool",
                                   line=167))
        arms = {a: mods[a].run for a in ARMS}
        if m == 8192:
            arms["again"] = mods["n3072_delivered"].run
        r = c.race(t, case, arms, notes)
        for a, line, claim in (("n3072_epi_0x001", 167, None), ("n3072_epi_0x08C", 169, "a")):
            if "n3072_delivered" in r and a in r:
                points.append(kb.point(place, r["n3072_delivered"], r[a], labels=(ARMS["n3072_delivered"], ARMS[a]),
                                       claim=claim, line=line))
        if "again" in r:
            points.append(kb.point(place, r["n3072_delivered"], r["again"],
                                   labels=(ARMS["n3072_delivered"], ARMS["n3072_delivered"] + ", again"),
                                   control=True, line=169))
    for line in notes:
        print(line)
    return {"points": points, "notes": notes, "finding": "see points"}

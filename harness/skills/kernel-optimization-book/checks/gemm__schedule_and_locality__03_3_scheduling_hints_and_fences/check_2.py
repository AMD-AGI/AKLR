"""gemm/schedule_and_locality.md lines 187 (E20, E36) and 212 (E21, E22, E23).

187: "Race LLVM's scheduler per tile: `amdgpu-sched-strategy=iterative-ilp` (or `max-ilp`, `max-memory-clause`,
`iterative-minreg`, `iterative-maxocc`); a misspelled name silently compiles the default. (E20) On a 256-VGPR bf16
tile `iterative-ilp` cut spills 9 -> 0 and ~2% of the time; `iterative-minreg` won <1% on another tile and doubled
this one. (E36) [fused-MoE stage 1/2: not measured here]"
212: "Where each K step's fragment reads are fenced from its MFMAs by `sched_barrier(0)` (aiter's `splitk_hgemm`
loop), read step kk+1's fragments before step kk's MFMAs. (E21, E22) +0.5-4% on most bf16 tiles, up to ~1% worse on
two, 2-4x slower on tiles already at 256 VGPRs (it spilled) ..."

Kernel: delivered gemm_n2304_k1536 (595f5d5c86d5c218), the E20/E22 kernel; its _CONFIGS entry overridden per arm
(variants/n2304_*): SCHED = amdgpu-sched-strategy (None: LLVM default; 'iterative_ilp' a misspelling), FPF = fragment
prefetch (FPF=0 also drops DSP at m in (1024, 4096], which requires FPF; n2304_fpf1_dsp0 is its pair there).
Tiles: m<=1024 64x128 (FPF1), <=4096 144x192 (FPF1 DSP1), <=12288 448x192 2-stage (iterative-ilp), else 256x288
persistent x2 (iterative-minreg). Register facts from isa.py (fresh process, FlyDSL ISA dump, cache off).
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb
import common as c
import isa

META = {"order": "gemm__schedule_and_locality__03_3_scheduling_hints_and_fences",
        "page": "gemm/schedule_and_locality.md", "statements": [187, 212]}
TEMPLATE = c.IMPLS + "gemm_n2304_k1536/595f5d5c86d5c218.json"
TILE = {893: "64x128 FPF1", 2732: "144x192 FPF1 DSP1", 6144: "448x192 2-stage", 9397: "448x192 2-stage",
        16384: "256x288 persistent"}
# m: (arms to time, the delivered arm)
ARMS = {
    893: ["fpf1", "fpf0", "sched_default", "sched_ilp"],
    2732: ["fpf1", "fpf1_dsp0", "fpf0", "sched_ilp"],
    6144: ["sched_ilp", "sched_default"],
    9397: ["sched_ilp", "sched_default", "sched_minreg", "sched_maxilp", "sched_typo", "fpf1"],
    16384: ["sched_minreg", "sched_default", "sched_ilp", "fpf1"],
}
NAME = {"fpf1": "fragment prefetch kk+1 (FPF=1)", "fpf0": "no fragment prefetch (FPF=0)",
        "fpf1_dsp0": "FPF=1, no refills in compute (DSP=0)", "sched_default": "sched-strategy default",
        "sched_ilp": "sched-strategy iterative-ilp", "sched_minreg": "sched-strategy iterative-minreg",
        "sched_maxilp": "sched-strategy max-ilp", "sched_typo": "sched-strategy 'iterative_ilp' (misspelled)"}


def run():
    points, notes = [], []
    mods = {}
    t = c.task(TEMPLATE, 2304, 1536, list(ARMS))
    for case in t.cases:
        m = int(kb._case_axes(case)["m"])
        place = {"op": "gemm", "n": 2304, "k": 1536, "m": m, "tile": TILE[m]}
        regs = {}
        for arm in ARMS[m]:
            try:
                regs[arm] = isa.facts(HERE / "variants" / f"n2304_{arm}", m)
            except Exception as e:
                regs[arm] = {"error": str(e)[-300:]}
            notes.append(f"m={m} {arm}: {json.dumps(regs[arm])}")
            mods.setdefault(arm, c.variant(f"n2304_{arm}"))
        arms = {arm: mods[arm].run for arm in ARMS[m]}
        delivered = ARMS[m][0]
        arms[delivered + " again"] = mods[delivered].run
        r = c.race(t, case, arms, notes)

        def pt(a, b, claim, line, **kw):
            if a in r and b in r:
                points.append(kb.point(place, r[a], r[b], labels=(NAME[a], NAME[b]), claim=claim, line=line,
                                       spill_a=regs[a].get("vgpr_spill_count"),
                                       spill_b=regs[b].get("vgpr_spill_count"),
                                       vgpr_a=regs[a].get("vgpr_count"), vgpr_b=regs[b].get("vgpr_count"), **kw))
        if m in (893, 2732):
            pt("fpf1", "fpf0", "a", 212)
            pt("sched_default" if m == 893 else "fpf1", "sched_ilp", None, 187)
        if m == 2732:
            pt("fpf1_dsp0", "fpf0", "a", 212)
        if m in (6144, 9397):
            pt("sched_ilp", "sched_default", "a", 187, original=m == 9397)
        if m == 9397:
            pt("sched_ilp", "sched_minreg", "a", 187, original=True)
            pt("sched_ilp", "sched_maxilp", None, 187)
            pt("sched_default", "sched_typo", "tie", 187)
            pt("sched_ilp", "fpf1", "a", 212, original=True)
        if m == 16384:
            pt("sched_minreg", "sched_default", "tie", 187, original=True)
            pt("sched_minreg", "sched_ilp", None, 187)
            pt("sched_minreg", "fpf1", "a", 212, original=True)
        if delivered + " again" in r:
            points.append(kb.point(place, r[delivered], r[delivered + " again"],
                                   labels=(NAME[delivered], NAME[delivered] + ", again"), control=True, line=187))
    for n in notes:
        print(n)
    return {"points": points, "notes": notes, "finding": "see points"}

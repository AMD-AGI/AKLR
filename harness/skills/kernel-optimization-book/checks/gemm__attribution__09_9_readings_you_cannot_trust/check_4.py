"""gemm/attribution.md §9, line 209 (E37, E45):
"In an ATT trace (rocprofv3 1.3.5), a wave waiting for a load is charged to the `s_waitcnt` that guards the load,
not to the MFMA that consumes the data (E45). So 1.8% VMEM wait next to 89.5% MFMA stall (E37) points to a busy
matrix pipe, not to hidden memory latency."

hipcc microbenchmarks (mb/mfma.hip) traced with rocprofv3 1.3.5 ATT on CU 1, all SIMDs, one dispatch a run; the
stall cycles of ATT's per-instruction table, summed over the loop's instructions (hit count at least half the
largest), split into s_waitcnt vmcnt / s_waitcnt lgkmcnt / MFMA / s_nop (the hazard
nops the compiler puts after an MFMA whose result is read next) / other. Beside each trace the kernel's MfmaUtil
(rocprofv3 counters, same program), which tells a busy matrix pipe from an idle one. Arms:
  att_gload     global load, then the MFMA that consumes it (E45's first case)
  att_lds       ds_read_b128, then the MFMA that consumes it (E45's second case)
  mfma16_indep  4 independent MFMA chains, no memory reads, at 1 and 4 waves per SIMD (E45's third case)
  mfma16_chain  one dependent MFMA chain at 1 wave per SIMD: the matrix pipe mostly idle (the inference's test)"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import prof

META = {"order": "gemm__attribution__09_9_readings_you_cannot_trust", "page": "gemm/attribution.md",
        "statements": [209]}

ARMS = [("att_gload", 1, True), ("att_lds", 1, True), ("mfma16_indep", 1, True), ("mfma16_indep", 4, False),
        ("mfma16_chain", 1, False), ("mfma16_chain", 4, False)]


def shares(table: list[dict]) -> dict:
    top = max(r["hits"] for r in table)
    loop = [r for r in table if r["hits"] >= top / 2]
    total = sum(r["stall"] for r in loop) or 1.0
    kind = {"vmcnt": 0.0, "lgkmcnt": 0.0, "mfma": 0.0, "s_nop": 0.0, "other": 0.0}
    for r in loop:
        i = r["inst"]
        k = ("vmcnt" if i.startswith("s_waitcnt") and "vmcnt" in i else
             "lgkmcnt" if i.startswith("s_waitcnt") and "lgkmcnt" in i else "mfma" if "mfma" in i else
             "s_nop" if i.startswith("s_nop") else "other")
        kind[k] += r["stall"]
    return {k: 100.0 * v / total for k, v in kind.items()}


def run():
    exe = prof.build_micro()
    points, notes = [], []
    for name, w, original in ARMS:
        place = {"op": "att_microbenchmark", "kernel": name, "waves_per_simd": w}
        per = {k: [] for k in ("vmcnt", "lgkmcnt", "mfma", "s_nop", "other")}
        for _ in range(2):
            got = shares(prof.att_stalls(prof.profile([exe, name, w, 1], att=True, tag="att_" + name, kernel=name)))
            for k in per:
                per[k].append(got[k])
        claimed = {("att_gload", "vmcnt"): 96.4, ("att_gload", "mfma"): 0.0, ("att_lds", "lgkmcnt"): 89.6,
                   ("att_lds", "mfma"): 0.4, ("mfma16_indep", "mfma"): 100.0}
        for k, v in per.items():
            c = claimed.get((name, k)) if w == 1 else None
            points.append(kb.value(place, v, what=f"ATT stall share: {k}", unit="%", claimed=c or None,
                                   tolerance_pct=5.0, line=209, original=original and c is not None))
        util = [x["MfmaUtil"] for x in prof.counters(prof.profile([exe, name, w, 3], pmc=["MfmaUtil"], tag="u_" + name),
                                                     name).values()]
        points.append(kb.value(place, util, what="MfmaUtil", unit="%", line=209))
        notes.append(f"{name} w={w}: MFMA {statistics.median(per['mfma']):.1f}% vmcnt {statistics.median(per['vmcnt']):.1f}% "
                     f"lgkmcnt {statistics.median(per['lgkmcnt']):.1f}% s_nop {statistics.median(per['s_nop']):.1f}% of loop stall, MfmaUtil {statistics.median(util):.0f}%")
    # control: one arm traced in a third process, against its first two
    again = shares(prof.att_stalls(prof.profile([exe, "att_gload", 1, 1], att=True, tag="ctl", kernel="att_gload")))
    points.append(kb.value({"op": "att_microbenchmark", "kernel": "att_gload", "waves_per_simd": 1, "repeat": 3},
                           [again["vmcnt"]], what="ATT stall share: vmcnt", unit="%", line=209, control=True))
    return {"points": points, "finding": "; ".join(notes)}

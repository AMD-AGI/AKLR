"""gemm/attribution.md §9, line 201 (E34, E46):
"`MfmaUtil` (`SQ_VALU_MFMA_BUSY_CYCLES` over `GRBM_GUI_ACTIVE`·SIMDs) can mislead across kernels: on grouped GEMMs,
a 1-wave-per-SIMD kernel read 32.2% against 63.8% for a 2-wave-per-SIMD kernel with the same MFMA count and wall
time 4% apart (E34). Wave count alone does not do that: at 1, 2 and 4 waves per SIMD a bf16 microbenchmark kept
busy cycles per MFMA fixed (E46). Before comparing kernels, check busy cycles against `SQ_INSTS_MFMA`, or compare
time per K iteration."

hipcc microbenchmarks (mb/mfma.hip): 256 blocks of 4*w waves, the same MFMA count (16384 per SIMD) at w = 1, 2, 4
waves per SIMD; independent MFMAs (bf16 16x16x32, bf16 32x32x16, fp8 16x16x32, f8f6f4 16x16x128 plain and with
MX scales) and a dependent chain (bf16 16x16x32, one accumulator). rocprofv3 1.3.5 counters, 3 dispatches a
kernel; the dispatch time is the kernel trace's. Not a kbcheck timing: the ruler is rocprofv3's counters."""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import prof

META = {"order": "gemm__attribution__09_9_readings_you_cannot_trust", "page": "gemm/attribution.md",
        "statements": [201]}

KERNELS = {"mfma16_indep": ("v_mfma_f32_16x16x32_bf16, 4 independent accumulators", 16.0, True),
           "mfma32_indep": ("v_mfma_f32_32x32x16_bf16, 2 independent accumulators", 32.0, True),
           "mfma16_chain": ("v_mfma_f32_16x16x32_bf16, one dependent chain", None, False),
           "fp8_k32": ("v_mfma_f32_16x16x32_fp8_fp8, 4 independent", None, False),
           "fp8_plain": ("v_mfma_f32_16x16x128_f8f6f4, 4 independent", None, False),
           "fp8_scaled": ("v_mfma_scale_f32_16x16x128_f8f6f4 (MX scales), 4 independent", None, False)}
PMC = ["SQ_INSTS_MFMA", "SQ_VALU_MFMA_BUSY_CYCLES", "GRBM_GUI_ACTIVE", "MfmaUtil"]


def run():
    exe = prof.build_micro()
    points, notes = [], []
    for name, (what, claimed, original) in KERNELS.items():
        util, dur = {}, {}
        for w in (1, 2, 4):
            out = prof.profile([exe, name, w, 3], pmc=PMC, tag=name)
            c = list(prof.counters(out, name).values())
            d = [(int(r["End_Timestamp"]) - int(r["Start_Timestamp"])) / 1e3 for r in prof.rows(out, "kernel_trace")]
            place = {"op": "mfma_microbenchmark", "mfma": what, "waves_per_simd": w, "mfma_per_simd": 16384}
            points.append(kb.value(place, [x["SQ_VALU_MFMA_BUSY_CYCLES"] / x["SQ_INSTS_MFMA"] for x in c],
                                   what="SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA", unit="cycles",
                                   claimed=claimed, tolerance_pct=2.0, line=201, original=original))
            util[w] = [x["MfmaUtil"] for x in c]
            dur[w] = [x["GRBM_GUI_ACTIVE"] for x in c]
            points.append(kb.value(place, util[w], what="MfmaUtil", unit="%", line=201))
            points.append(kb.value(place, d, what="dispatch time (kernel trace)", unit="us", line=201))
        for w in (2, 4):
            # MfmaUtil(w) / MfmaUtil(1) against GRBM_GUI_ACTIVE(1) / GRBM_GUI_ACTIVE(w): 1.0 if MfmaUtil only
            # follows the kernel's time at a fixed MFMA count
            r = [statistics.median(util[w]) / statistics.median(util[1]) /
                 (statistics.median(dur[1]) / statistics.median(dur[w]))]
            points.append(kb.value({"op": "mfma_microbenchmark", "mfma": what, "waves_per_simd": w,
                                    "against_waves_per_simd": 1, "mfma_per_simd": 16384}, r,
                                   what="MfmaUtil ratio over inverse GRBM_GUI_ACTIVE ratio", unit="x",
                                   claimed=1.0, tolerance_pct=2.0, line=201, original=original))
        notes.append(f"{name}: MfmaUtil {statistics.median(util[1]):.1f}/{statistics.median(util[2]):.1f}/"
                     f"{statistics.median(util[4]):.1f}% at 1/2/4 waves per SIMD")
    # control: the same kernel profiled twice
    a = prof.counters(prof.profile([exe, "mfma32_indep", 1, 3], pmc=PMC, tag="ctl"))
    points.append(kb.value({"op": "mfma_microbenchmark", "mfma": KERNELS["mfma32_indep"][0], "waves_per_simd": 1,
                            "repeat": "second process"},
                           [x["SQ_VALU_MFMA_BUSY_CYCLES"] / x["SQ_INSTS_MFMA"] for x in a.values()],
                           what="SQ_VALU_MFMA_BUSY_CYCLES / SQ_INSTS_MFMA", unit="cycles", claimed=32.0,
                           tolerance_pct=2.0, line=201, control=True))
    return {"points": points, "finding": "busy cycles per MFMA are fixed by the instruction (16 or 32) at every wave "
            "count and with a dependent chain; MfmaUtil moves with time only: " + "; ".join(notes)}

"""gemm/attribution.md §9, line 206 (E35, E36, E47):
"`SQ_LEVEL_WAVES` and `SQ_ACCUM_PREV_HIRES` read 0 when requested directly in rocprofv3 on gfx950 (E35, E36, E47);
rocprofv3 1.3.5's derived `MeanOccupancyPerCU`, `VmemLatency` and `LdsLatency` read plausible values (E47). Wait
counters cannot separate `vmcnt` waits from barrier waits there; use probes."

hipcc microbenchmarks (mb/mfma.hip) under rocprofv3 1.3.5, 3 dispatches a kernel and counter set. Ground truth
beside each derived counter: the waves a CU holds by construction (256 blocks of 4*w waves, one block per CU, the
MFMA loop keeps them all resident) for MeanOccupancyPerCU; for the latencies, a dependent chain (pointer chase)
of global loads or of LDS reads in one wave per CU, timed in the kernel with clock64 (s_memtime), cycles per step."""
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import prof

META = {"order": "gemm__attribution__09_9_readings_you_cannot_trust", "page": "gemm/attribution.md",
        "statements": [206]}

RAW_SETS = [["SQ_LEVEL_WAVES", "SQ_WAVES"], ["SQ_ACCUM_PREV_HIRES", "SQ_WAVES"],
            ["SQ_LEVEL_WAVES", "SQ_ACCUM_PREV_HIRES", "SQ_WAVES"]]
# kernel, waves per SIMD argument, launched waves per dispatch, resident waves per CU by construction
KERNELS = [("mfma16_indep", 1, 1024, 4), ("mfma16_indep", 4, 4096, 16), ("stream_read", 1, 16384, None),
           ("chase_global", 1, 256, 1), ("chase_lds", 1, 256, 1)]


def cycles_per_step(out) -> float | None:
    m = re.search(r"CYCLES_PER_STEP ([\d.]+)", (out / "stdout.txt").read_text())
    return float(m.group(1)) if m else None


def run():
    exe = prof.build_micro()
    points, notes = [], []
    for name, w, launched, resident in KERNELS:
        place = {"op": "counter_microbenchmark", "kernel": name, "waves_per_simd_arg": w}
        for counters in RAW_SETS:
            c = list(prof.counters(prof.profile([exe, name, w, 3], pmc=counters, tag=name), name).values())
            for counter in counters:
                claimed = float(launched) if counter == "SQ_WAVES" else None
                points.append(kb.value({**place, "pass": "+".join(counters)}, [x[counter] for x in c],
                                       what=counter, unit="count", claimed=claimed, tolerance_pct=0.5, line=206,
                                       original=counter != "SQ_WAVES"))
        c = list(prof.counters(prof.profile([exe, name, w, 3], pmc=["MeanOccupancyPerCU", "OccupancyPercent"],
                                            tag=name), name).values())
        occ = [x["MeanOccupancyPerCU"] for x in c]
        points.append(kb.value(place, occ, what="MeanOccupancyPerCU", unit="waves", claimed=resident,
                               tolerance_pct=10.0, line=206, original=True))
        points.append(kb.value(place, [x["MeanOccupancyPerCU"] / 32 * 100 / x["OccupancyPercent"] for x in c],
                               what="MeanOccupancyPerCU/32 over OccupancyPercent", unit="x", claimed=1.0,
                               tolerance_pct=2.5, line=206))
        for metric in ("VmemLatency", "LdsLatency"):
            out = prof.profile([exe, name, w, 3], pmc=[metric], tag=name)
            c = list(prof.counters(out, name).values())
            truth = cycles_per_step(out)
            relevant = (metric == "VmemLatency" and name == "chase_global") or (metric == "LdsLatency" and name == "chase_lds")
            points.append(kb.value(place, [x[metric] for x in c], what=metric, unit="cycles",
                                   claimed=truth if relevant else None, tolerance_pct=15.0, line=206,
                                   original=True, clock64_cycles_per_step=truth))
            if relevant:
                notes.append(f"{metric} {statistics.median([x[metric] for x in c]):.0f} cycles against "
                             f"{truth:.0f} cycles per dependent step from clock64 ({name})")
        notes.append(f"MeanOccupancyPerCU {statistics.median(occ):.2f} on {name} w={w} (resident {resident})")
    # control: SQ_WAVES of one kernel in its own pass
    c = list(prof.counters(prof.profile([exe, "mfma16_indep", 1, 3], pmc=["SQ_WAVES"], tag="ctl"), "mfma16_indep").values())
    points.append(kb.value({"op": "counter_microbenchmark", "kernel": "mfma16_indep", "waves_per_simd_arg": 1,
                            "pass": "SQ_WAVES alone"}, [x["SQ_WAVES"] for x in c], what="SQ_WAVES", unit="count",
                           claimed=1024.0, tolerance_pct=0.5, line=206, control=True))
    return {"points": points, "finding": "; ".join(notes)}

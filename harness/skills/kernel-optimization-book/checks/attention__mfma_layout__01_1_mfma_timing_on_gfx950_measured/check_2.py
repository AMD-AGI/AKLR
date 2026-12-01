"""attention/mfma_layout.md, section 1, l.56:

  "One MFMA pipe per SIMD: MFMA streams of two waves on one SIMD run one after the other, and the shadow is shared
   by every wave on that SIMD *(field, E3)*. exp and mul draw on the same shadow (softmax.md §1)."

E3: 2026-10, gfx950, hipcc inline asm, per-SIMD window max(t1) - min(t0): two 16x16x32 MFMA streams on one SIMD
272.1 and 527.1 cycles per iteration; a wave streaming v_exp_f32 or v_mul_f32 beside a 16x16x32 stream 404.7
against 284.1 cycles alone, about 7.5 cycles per MFMA.

Kernels: mfma_bench.py (generated HIP inline asm, compiled at run time), one workgroup of 5 waves on one CU; waves
w and w + 4 share a SIMD (HW_REG_HW_ID read in the kernel and returned with the points). Roles: the 'main' waves
stream MFMAs (64 per loop iteration), 'partner' waves stream v_exp_f32 or v_mul_f32 (64 per iteration), on the
same SIMD as wave 0 (wave 4) or on another one (wave 1). Two rulers: s_memtime inside the kernel (cycles per unit
of a wave, taken inside kbcheck's card() and quiet()), and kbcheck's graph ruler on the kernel time.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import mfma_bench as mb  # noqa: E402

META = {"order": "attention__mfma_layout__01_1_mfma_timing_on_gfx950_measured", "page": "attention/mfma_layout.md",
        "statements": [56]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
V = mb.variant


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))  # only for kbcheck's clock
    same, other = [0, 4], [0, 1]
    var = {
        "mfma x2 same SIMD": V("16x16x32", waves=5, main=same, partners=[]),
        "mfma x2 two SIMDs": V("16x16x32", waves=5, main=other, partners=[]),
        "mfma x1": V("16x16x32", waves=5, main=[0], partners=[]),
        "mfma x4 four SIMDs": V("16x16x32", waves=5, main=[0, 1, 2, 3], partners=[]),
    }
    for kind in ("exp", "mul"):
        var[f"mfma + {kind} wave same SIMD"] = V("16x16x32", waves=5, main=[0], partners=[4], partner=kind)
        var[f"mfma + {kind} wave other SIMD"] = V("16x16x32", waves=5, main=[0], partners=[1], partner=kind)
        var[f"{kind} wave alone"] = V("16x16x32", waves=5, main=[], partners=[4], partner=kind)
    for atom, kind, ke, km in (("16x16x32", "exp", 1, 0), ("16x16x32", "mul", 0, 2), ("32x32x16", "exp", 0, 0),
                               ("32x32x16", "exp", 3, 0)):
        var[f"{atom}+{ke}e{km}m + {kind} wave same SIMD"] = V(atom, k_exp=ke, k_mul=km, waves=5, main=[0],
                                                              partners=[4], partner=kind)
    bench = mb.Bench(list(var.values()))
    hw = {}

    # ---- (1) s_memtime inside the kernel ---------------------------------------------------------------------------
    with kb.card(), kb.quiet():
        # two MFMA streams: the window from the first start to the last end, per MFMA of one wave
        for key, claimed in (("mfma x1", 16), ("mfma x2 two SIMDs", 16), ("mfma x2 same SIMD", 32),
                             ("mfma x4 four SIMDs", 16)):
            r = bench.cycles(var[key], 16)
            hw[key] = r["hw"]
            points.append(kb.value({"op": "mfma_microbench", "atom": "16x16x32", "streams": key},
                                   r["windows"], what="window cycles per MFMA of one wave (s_memtime)",
                                   unit="cycles", claimed=claimed, tolerance_pct=5.0, original="same" in key,
                                   line=56))
        # the MFMA wave while a VALU wave streams beside it (the partner runs longer than it: np = 4n)
        for kind in ("exp", "mul"):
            for where in ("same SIMD", "other SIMD"):
                key = f"mfma + {kind} wave {where}"
                r = bench.cycles(var[key], 16, 64)
                hw[key] = r["hw"]
                points.append(kb.value({"op": "mfma_microbench", "atom": "16x16x32", "measured_wave": "MFMA",
                                        "beside": f"{kind} stream, {where}"}, r["readings"][0],
                                       what="cycles per MFMA of the MFMA wave (s_memtime slope)", unit="cycles",
                                       claimed=16, tolerance_pct=5.0, original=where == "same SIMD", line=56))
        # the VALU wave while an MFMA stream runs beside it for longer (n = 64, np = 2): does it get the shadow?
        for kind, alone_claim, shadow_claim in (("exp", 8, 16), ("mul", 4, 8)):
            r = bench.cycles(var[f"{kind} wave alone"], 0, 8)
            points.append(kb.value({"op": "mfma_microbench", "measured_wave": kind, "beside": "nothing"},
                                   r["readings"][4], what=f"cycles per v_{kind}_f32 (s_memtime slope)",
                                   unit="cycles", claimed=alone_claim, tolerance_pct=10.0, line=56))
            for where, wave in (("same SIMD", 4), ("other SIMD", 1)):
                key = f"mfma + {kind} wave {where}"
                r = bench.cycles(var[key], 64, 2)
                points.append(kb.value({"op": "mfma_microbench", "measured_wave": kind,
                                        "beside": f"16x16x32 MFMA stream, {where}"}, r["readings"][wave],
                                       what=f"cycles per v_{kind}_f32 (s_memtime slope)", unit="cycles",
                                       claimed=shadow_claim if where == "same SIMD" else alone_claim,
                                       tolerance_pct=10.0, original=where == "same SIMD", line=56))
        for atom, kind, ke, km, claim in (("16x16x32", "exp", 1, 0, None), ("16x16x32", "mul", 0, 2, None),
                                          ("32x32x16", "exp", 0, 0, 32 / 3), ("32x32x16", "exp", 3, 0, None)):
            key = f"{atom}+{ke}e{km}m + {kind} wave same SIMD"
            n = 64 if atom == "16x16x32" else 32
            r = bench.cycles(var[key], n, 2)
            # 'total': the partner's whole time over its units; it finishes only after the MFMA wave if starved
            points.append(kb.value({"op": "mfma_microbench", "measured_wave": kind,
                                    "beside": f"{atom} MFMA + {ke} exp + {km} mul per MFMA, same SIMD"},
                                   [r["total"][4]], what=f"cycles per v_{kind}_f32, whole partner time",
                                   unit="cycles", claimed=claim, tolerance_pct=10.0, line=56,
                                   mfma_wave_cycles=r["per_wave"].get(0),
                                   mfma_wave_units=3 * n * 64, partner_units=3 * 2 * 64))

    # ---- (2) kbcheck's graph ruler ---------------------------------------------------------------------------------
    n = 32
    arms = {
        "two MFMA waves, two SIMDs": bench.launcher(var["mfma x2 two SIMDs"], n),
        "two MFMA waves, one SIMD": bench.launcher(var["mfma x2 same SIMD"], n),
        "one MFMA wave": bench.launcher(var["mfma x1"], n),
        "one MFMA wave (copy)": bench.launcher(var["mfma x1"], n),
        "four MFMA waves, four SIMDs": bench.launcher(var["mfma x4 four SIMDs"], n),
        # partner exps: 2 per MFMA in count (np = 2n), mul 4 per MFMA (np = 4n): twice what the shadow holds
        "MFMA wave + exp wave (2/MFMA), other SIMD": bench.launcher(var["mfma + exp wave other SIMD"], n, 2 * n),
        "MFMA wave + exp wave (2/MFMA), same SIMD": bench.launcher(var["mfma + exp wave same SIMD"], n, 2 * n),
        "MFMA wave + mul wave (4/MFMA), other SIMD": bench.launcher(var["mfma + mul wave other SIMD"], n, 4 * n),
        "MFMA wave + mul wave (4/MFMA), same SIMD": bench.launcher(var["mfma + mul wave same SIMD"], n, 4 * n),
        # partner exps 1 per MFMA, mul 2 per MFMA: what the shadow holds
        "MFMA wave + exp wave (1/MFMA), same SIMD": bench.launcher(var["mfma + exp wave same SIMD"], n, n),
        "MFMA wave + mul wave (2/MFMA), same SIMD": bench.launcher(var["mfma + mul wave same SIMD"], n, 2 * n),
    }
    t = kb.time_arms(task, arms)
    P = {"op": "mfma_microbench", "atom": "16x16x32", "mfma_units_per_wave": 3 * n * 64}

    def cmp(place, a, b, claim, original=False, **kw):
        points.append(kb.point(dict(P, **place), t[a], t[b], labels=(a, b), claim=claim, original=original,
                               line=56, **kw))

    cmp({"case": "control"}, "one MFMA wave", "one MFMA wave (copy)", None, control=True)
    cmp({"case": "two MFMA streams"}, "two MFMA waves, two SIMDs", "two MFMA waves, one SIMD", "a", True,
        predicted_ratio=2.0)
    cmp({"case": "MFMA streams on separate SIMDs"}, "one MFMA wave", "four MFMA waves, four SIMDs", "tie")
    cmp({"case": "VALU wave twice the shadow"}, "MFMA wave + exp wave (2/MFMA), other SIMD",
        "MFMA wave + exp wave (2/MFMA), same SIMD", "a", True,
        predicted_ratio="1.5: half the exps in the MFMA wave's shadow, the rest alone after it")
    cmp({"case": "VALU wave twice the shadow, mul"}, "MFMA wave + mul wave (4/MFMA), other SIMD",
        "MFMA wave + mul wave (4/MFMA), same SIMD", "a", True,
        predicted_ratio="1.5: half the muls in the MFMA wave's shadow, the rest alone after it")
    cmp({"case": "VALU wave = the shadow"}, "one MFMA wave", "MFMA wave + exp wave (1/MFMA), same SIMD", "tie")
    cmp({"case": "VALU wave = the shadow, mul"}, "one MFMA wave", "MFMA wave + mul wave (2/MFMA), same SIMD", "tie")
    return {"points": points, "hw": {k: {str(w): h for w, h in v.items()} for k, v in hw.items()},
            "finding": "see the value and comparison lines"}

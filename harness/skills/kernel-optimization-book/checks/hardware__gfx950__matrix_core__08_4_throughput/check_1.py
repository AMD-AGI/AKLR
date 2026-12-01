"""hardware/gfx950/matrix_core.md, section 4 "Throughput", l.216 (unmarked):

  "Co-execution: Table 38's WAR row is headed "Co-Execution Anti-Dependency" and says "XDL and VALU could access
  arch VGPR". With §7.6's "insert NOPs (or independent VALU instructions)" and the ch07 introduction's "a certain
  amount of independent instructions", it implies that other instructions execute while an MFMA is in flight."

The measurable relation: a kernel issuing MFMAs interleaved with independent VALU ops takes less than the MFMAs
alone plus the VALU ops alone (serial sum), and as long as the MFMAs alone while the VALU fits the MFMA's cycles.
Arms are one-workgroup HIP inline-asm loops (mfma_bench.py, a copy of the one of
attention__mfma_layout__01_1_mfma_timing_on_gfx950_measured, compiled with hipcc at run time), timed with kbcheck's
graph ruler. The serial sum per round is t(MFMA only) + t(VALU only) - t(empty kernel), the three read in the
same round. Places: atom (16x16x32, 32x32x16 bf16), VALU kind and count (inside and past the MFMA's cycles),
VALU in the same wave or in another wave on the same SIMD (waves 0 and 4), and an MFMA in another wave on the
same SIMD (the case where no co-execution is expected: one matrix pipe per SIMD).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import mfma_bench as mb  # noqa: E402

META = {"order": "hardware__gfx950__matrix_core__08_4_throughput", "page": "hardware/gfx950/matrix_core.md",
        "statements": [216]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
V = mb.variant
LINE = 216


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))  # only for kbcheck's clock: no GEMM is timed
    n = 16  # iterations of 64 units per phase; 3 phases -> 3072 MFMAs per main wave

    # in-wave places: (atom, k_exp, k_mul)
    inwave = [("16x16x32", 1, 0), ("16x16x32", 0, 2), ("16x16x32", 2, 0), ("16x16x32", 4, 0),
              ("32x32x16", 3, 0), ("32x32x16", 6, 0)]
    variants = {}
    for atom in ("16x16x32", "32x32x16"):
        variants[f"{atom} mfma"] = V(atom)
        variants[f"{atom} empty"] = V(atom)            # launched with n=0
        # MFMA on wave 0; wave 4 (same SIMD) runs a stream of exps / MFMAs of the same count
        variants[f"{atom} mfma +w4 exp"] = V(atom, waves=5, main=[0], partners=[4], partner="exp")
        variants[f"{atom} mfma +w4 mfma"] = V(atom, waves=5, main=[0], partners=[4], partner="mfma")
        variants[f"{atom} w4 exp only"] = V(atom, waves=5, main=[], partners=[4], partner="exp")
    for atom, e, m in inwave:
        variants[f"{atom} mfma+{e}e{m}m"] = V(atom, k_exp=e, k_mul=m)
    variants["exp only"] = V("16x16x32", main=[], partners=[0], partner="exp")
    variants["mul only"] = V("16x16x32", main=[], partners=[0], partner="mul")
    bench = mb.Bench(list({mb.name_of(v): v for v in variants.values()}.values()))

    def L(key, nn, np_=0):
        return bench.launcher(variants[key], nn, np_)

    def serial(t, a, b, e):
        return [x + y - z for x, y, z in zip(t[a], t[b], t[e])]

    for atom in ("16x16x32", "32x32x16"):
        arms = {"mfma": L(f"{atom} mfma", n), "mfma copy": L(f"{atom} mfma", n), "empty": L(f"{atom} empty", 0)}
        for a2, e, m in inwave:
            if a2 != atom:
                continue
            arms[f"+{e}e{m}m"] = L(f"{atom} mfma+{e}e{m}m", n)
            # the same VALU ops alone: the partner loop issues 64 ops per iteration
            if e:
                arms[f"exp x{e}"] = L("exp only", 0, n * e)
            if m:
                arms[f"mul x{m}"] = L("mul only", 0, n * m)
        arms["+w4 exp"] = L(f"{atom} mfma +w4 exp", n, n)
        arms["w4 exp only"] = L(f"{atom} w4 exp only", 0, n)
        arms["+w4 mfma"] = L(f"{atom} mfma +w4 mfma", n, n)
        t = kb.time_arms(task, arms)
        p0 = {"op": "mfma_microbench", "atom": atom, "mfmas_per_wave": 3 * n * 64, "code": "inline asm"}
        points.append(kb.point(dict(p0, valu="none", where="same wave"), t["mfma"], t["mfma copy"],
                               labels=(f"{atom} MFMA only", f"{atom} MFMA only (copy)"), control=True, line=LINE))
        for a2, e, m in inwave:
            if a2 != atom:
                continue
            key = f"+{e}e{m}m"
            vname = (f"{e} v_exp_f32" if e else f"{m} v_mul_f32") + " per MFMA"
            alone = f"exp x{e}" if e else f"mul x{m}"
            place = dict(p0, valu=vname, where="same wave")
            points.append(kb.point(place, t[key], serial(t, "mfma", alone, "empty"),
                                   labels=(f"{atom} MFMA interleaved with {vname}",
                                           f"serial sum: MFMA only + VALU only - empty"),
                                   claim="a", original=True, line=LINE))
            points.append(kb.point(dict(place, compare="vs MFMA only"), t["mfma"], t[key],
                                   labels=(f"{atom} MFMA only", f"{atom} MFMA interleaved with {vname}"),
                                   claim=None, original=False, line=LINE))
        place = dict(p0, valu="64 v_exp_f32 per 64 MFMA", where="wave 4, same SIMD")
        points.append(kb.point(place, t["+w4 exp"], serial(t, "mfma", "w4 exp only", "empty"),
                               labels=(f"{atom} MFMA wave 0 + exp wave 4 together",
                                       "serial sum: MFMA only + exp wave only - empty"),
                               claim="a", original=False, line=LINE))
        points.append(kb.point(dict(place, compare="vs MFMA only"), t["mfma"], t["+w4 exp"],
                               labels=(f"{atom} MFMA wave 0 alone", f"{atom} MFMA wave 0 + exp wave 4"),
                               claim=None, original=False, line=LINE))
        place = dict(p0, valu="none; wave 4 issues the same MFMA stream", where="wave 4, same SIMD")
        points.append(kb.point(place, t["+w4 mfma"], serial(t, "mfma", "mfma", "empty"),
                               labels=(f"{atom} MFMA wave 0 + MFMA wave 4 together",
                                       "serial sum: 2 x MFMA only - empty"),
                               claim=None, original=False, line=LINE))
    return {"points": points,
            "finding": "VALU ops (same wave, or another wave on the SIMD) overlap in-flight MFMAs: interleaved "
                       "time is below the serial sum; a second MFMA stream on the same SIMD does not overlap"}

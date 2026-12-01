"""attention/mfma_layout.md, section 1 "MFMA timing on gfx950 (measured)", one wave on one SIMD:

  l.46 | v_mfma_f32_16x16x32_bf16 | 16 | 8 | 8: one v_exp_f32 or two v_mul_f32 *(field, E1, E2)*
  l.47 | v_mfma_f32_32x32x16_bf16 | 32 | 8 | 24: three exps or six multiplies *(field, E1, E2)*
  l.48 | v_mfma_f32_16x16x16_bf16 | 16 | 4 | 12: one exp or three multiplies *(field, E1, E2)*
  l.50 An MFMA followed by k VALU ops takes max(pipe cycles, X + 8*k_exp + 4*k_mul) cycles in one wave, X = 8 for
       16x16x32 and 32x32x16, 4 for 16x16x16; every microbenchmark point fit exactly (E2). Each exp or multiply
       beyond the shadow adds its full cost.
  l.53 A chain dependent through srcC runs at the pipe rate: the compiler inserts no s_nop ... Two or four
       independent accumulators run at the same 16 or 32 cycles per instruction (E1). Splitting an accumulation
       into independent chains buys no latency ILP.
  l.58 16x16x16_bf16 takes as long as 16x16x32 for half the K, i.e. half the MAC rate (E1, E2).
  l.60 16x16x32 and 32x32x16 have the same MAC rate (512 MAC per cycle), but per MAC the 32x32x16 atom leaves 1.5x
       the VALU shadow (unmarked).

E1/E2: 2026-10, gfx950, hipcc inline asm, s_memtime slope method, median of 7 launches, one wave.

Two rulers. (1) The evidence's own: generated HIP inline-asm loops (mfma_bench.py, compiled with hipcc at run time),
one workgroup of one wave, s_memtime read in the kernel; cycles per unit = the difference of the per-iteration
s_memtime slopes of a 64-unit and a 32-unit loop body over 32 units (loop overhead cancels), median of 7 launches,
taken inside kbcheck's card() and quiet(). (2) kbcheck's graph ruler: the kernel time of the same one-wave kernels
(paired rounds), for the comparisons the table implies (an exp inside the shadow costs nothing, one beyond it costs).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import mfma_bench as mb  # noqa: E402

META = {"order": "attention__mfma_layout__01_1_mfma_timing_on_gfx950_measured", "page": "attention/mfma_layout.md",
        "statements": [46, 47, 48, 50, 53, 58, 60]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
V = mb.variant
PIPE = {"16x16x32": 16, "32x32x16": 32, "16x16x16": 16}
X = {"16x16x32": 8, "32x32x16": 8, "16x16x16": 4}
LINE = {"16x16x32": 46, "32x32x16": 47, "16x16x16": 48}
# the grid of l.50: k_exp and k_mul on both sides of each shadow
GRID = {
    "16x16x32": [(e, 0) for e in range(0, 5)] + [(0, m) for m in range(1, 7)] + [(1, 1), (1, 2), (2, 2)],
    "32x32x16": [(e, 0) for e in range(0, 7)] + [(0, m) for m in (2, 4, 6, 7, 8, 10, 12)] + [(1, 4), (2, 2), (2, 3), (3, 1)],
    "16x16x16": [(e, 0) for e in range(0, 5)] + [(0, m) for m in range(1, 7)] + [(1, 1), (1, 2), (2, 1)],
}
# the table's rows: the MFMA alone, the shadow filled by exps / muls, and one op past it
TABLE = {"16x16x32": [(0, 0), (1, 0), (2, 0), (0, 2), (0, 3)], "32x32x16": [(0, 0), (3, 0), (4, 0), (0, 6), (0, 7)],
         "16x16x16": [(0, 0), (1, 0), (2, 0), (0, 3), (0, 4)]}
# another place for l.50: the exps form one dependent chain (each reads the previous one's result), as in softmax
DEP = [("16x16x32", 1), ("16x16x32", 2), ("32x32x16", 3), ("32x32x16", 4), ("16x16x16", 1), ("16x16x16", 2)]


def formula(atom, e, m):
    return max(PIPE[atom], X[atom] + 8 * e + 4 * m)


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))  # only for kbcheck's clock: no GEMM is timed

    # ---- variants ------------------------------------------------------------------------------------------------
    cyc_variants = []
    for atom, grid in GRID.items():
        for e, m in grid:
            for u in (32, 64):
                cyc_variants.append(V(atom, k_exp=e, k_mul=m, unroll=u))
    for atom, e in DEP:
        for u in (32, 64):
            cyc_variants.append(V(atom, k_exp=e, dep=1, unroll=u))
    for atom in PIPE:
        for c in (2, 4):
            for u in (32, 64):
                cyc_variants.append(V(atom, chains=c, unroll=u))
        for c in (1, 4):
            for u in (32, 64):
                cyc_variants.append(V(atom, chains=c, builtin=1, unroll=u))
    ruler = {
        "16x16x32": [V("16x16x32"), V("16x16x32", k_exp=1), V("16x16x32", k_mul=2), V("16x16x32", k_exp=2),
                     V("16x16x32", k_mul=3), V("16x16x32", chains=4), V("16x16x32", builtin=1),
                     V("16x16x32", builtin=1, chains=4)],
        "32x32x16": [V("32x32x16"), V("32x32x16", k_exp=3), V("32x32x16", k_mul=6), V("32x32x16", k_exp=4),
                     V("32x32x16", k_mul=7), V("32x32x16", chains=4)],
        "16x16x16": [V("16x16x16"), V("16x16x16", k_exp=1), V("16x16x16", k_mul=3), V("16x16x16", k_exp=2),
                     V("16x16x16", k_mul=4)],
    }
    allv = {mb.name_of(v): v for v in cyc_variants + [v for vs in ruler.values() for v in vs]}
    bench = mb.Bench(list(allv.values()))

    # ---- (1) in-kernel cycles per unit, loop overhead cancelled --------------------------------------------------
    def per_unit(v, n=16):
        r64 = bench.cycles(dict(v, unroll=64), n)
        r32 = bench.cycles(dict(v, unroll=32), n)
        # per-launch pairs: slope per iteration of 64 units minus that of 32 units, over 32 units
        a, b = r64["readings"][0], r32["readings"][0]
        return [(x * 64 - y * 32) / 32 for x, y in zip(a, b)], r64["per_wave"][0]

    with kb.card(), kb.quiet():
        for atom, grid in GRID.items():
            for e, m in grid:
                vals, raw64 = per_unit(V(atom, k_exp=e, k_mul=m))
                place = {"op": "mfma_microbench", "atom": atom, "k_exp": e, "k_mul": m, "waves_per_simd": 1,
                         "chains": 1, "code": "inline asm"}
                points.append(kb.value(place, vals, what="cycles per MFMA+VALU unit (s_memtime, u64-u32)",
                                       unit="cycles", claimed=formula(atom, e, m), tolerance_pct=2.0,
                                       original=True, line=50, raw_u64=raw64))
                if (e, m) in TABLE[atom]:
                    points.append(kb.value(place, vals, what="cycles per unit, table row (s_memtime, u64-u32)",
                                           unit="cycles", claimed=formula(atom, e, m), tolerance_pct=2.0,
                                           original=True, line=LINE[atom], raw_u64=raw64))
            for a2, e in DEP:
                if a2 != atom:
                    continue
                vals, _ = per_unit(V(atom, k_exp=e, dep=1))
                points.append(kb.value({"op": "mfma_microbench", "atom": atom, "k_exp": e, "k_mul": 0,
                                        "waves_per_simd": 1, "chains": 1, "code": "inline asm",
                                        "exps": "one dependent chain"}, vals,
                                       what="cycles per MFMA+VALU unit (s_memtime, u64-u32)", unit="cycles",
                                       claimed=formula(atom, e, 0), tolerance_pct=2.0, original=False, line=50))
            for c in (2, 4):
                vals, _ = per_unit(V(atom, chains=c))
                points.append(kb.value({"op": "mfma_microbench", "atom": atom, "k_exp": 0, "k_mul": 0,
                                        "waves_per_simd": 1, "chains": c, "code": "inline asm"},
                                       vals, what="cycles per MFMA (s_memtime, u64-u32)", unit="cycles",
                                       claimed=PIPE[atom], tolerance_pct=2.0, original=True, line=53))
            for c in (1, 4):
                vals, _ = per_unit(V(atom, chains=c, builtin=1))
                points.append(kb.value({"op": "mfma_microbench", "atom": atom, "k_exp": 0, "k_mul": 0,
                                        "waves_per_simd": 1, "chains": c, "code": "compiler builtin"},
                                       vals, what="cycles per MFMA (s_memtime, u64-u32)", unit="cycles",
                                       claimed=PIPE[atom], tolerance_pct=2.0, original=c == 1,
                                       line=53 if c > 1 else LINE[atom]))

    # the compiler's code for a srcC-dependent chain: s_nop between the MFMAs of the loop body
    nops = {}
    for atom in PIPE:
        for c in (1, 4):
            v = V(atom, chains=c, builtin=1)
            text = mb.assembly(list(allv.values()), mb.name_of(v))
            loops = []
            for part in text.split("; =>This Inner Loop Header")[1:]:
                loops.append(part.split("s_cbranch_scc1")[0])
            inner = [ln.strip() for body in loops for ln in body.splitlines() if ln.strip().startswith("s_nop")]
            nops[f"{atom} chains={c}"] = inner
            points.append(kb.value({"op": "mfma_microbench", "atom": atom, "chains": c, "code": "compiler builtin",
                                    "what": "s_nop in the two timed loops (2 x 64 MFMAs)"},
                                   [float(len(inner))], what="s_nop instructions inside the loops", unit="count",
                                   claimed=None, original=True, line=53, nops=inner))

    # ---- (2) kbcheck's graph ruler: kernel time of one-wave kernels ----------------------------------------------
    def arms_of(vs, n):
        return {mb.name_of(v): bench.launcher(v, n) for v in vs}

    def label(v):
        parts = [f"{v['atom']} MFMA"]
        if v["k_exp"]:
            parts.append(f"+{v['k_exp']} v_exp_f32")
        if v["k_mul"]:
            parts.append(f"+{v['k_mul']} v_mul_f32")
        parts.append(f"{v['chains']} acc chain{'s' if v['chains'] > 1 else ''}")
        parts.append("compiler builtin" if v["builtin"] else "inline asm")
        return ", ".join(parts)

    for atom, vs in ruler.items():
        n = 32 if PIPE[atom] == 16 else 16
        arms = arms_of(vs, n)
        base = mb.name_of(vs[0])
        arms["control copy"] = bench.launcher(vs[0], n)
        t = kb.time_arms(task, arms)
        place0 = {"op": "mfma_microbench", "atom": atom, "waves_per_simd": 1, "units": 3 * n * 64}
        points.append(kb.point(dict(place0, k_exp=0, k_mul=0), t[base], t["control copy"],
                               labels=(label(vs[0]), label(vs[0]) + " (copy)"), control=True, line=LINE[atom]))
        for v in vs[1:]:
            name = mb.name_of(v)
            if v["chains"] > 1 or v["builtin"]:
                if v["chains"] > 1 and v["builtin"]:
                    a = mb.name_of(V(atom, builtin=1))
                    points.append(kb.point(dict(place0, chains=4, code="compiler builtin"), t[a], t[name],
                                           labels=(label(V(atom, builtin=1)), label(v)), claim="tie",
                                           original=True, line=53))
                elif v["chains"] > 1:
                    points.append(kb.point(dict(place0, chains=4, code="inline asm"), t[base], t[name],
                                           labels=(label(vs[0]), label(v)), claim="tie", original=True, line=53))
                continue
            inside = X[atom] + 8 * v["k_exp"] + 4 * v["k_mul"] <= PIPE[atom]
            points.append(kb.point(dict(place0, k_exp=v["k_exp"], k_mul=v["k_mul"]), t[base], t[name],
                                   labels=(label(vs[0]), label(v)), claim="tie" if inside else "a",
                                   original=True, line=LINE[atom],
                                   predicted_ratio=formula(atom, v["k_exp"], v["k_mul"]) / PIPE[atom]))

    # l.58 and l.60: same instruction count, and same MAC count
    vs = {"16x16x32 n": (V("16x16x32"), 32), "16x16x16 n": (V("16x16x16"), 32), "16x16x16 2n": (V("16x16x16"), 64),
          "32x32x16 n/2": (V("32x32x16"), 16)}
    arms = {k: bench.launcher(v, n) for k, (v, n) in vs.items()}
    t = kb.time_arms(task, arms)
    p = {"op": "mfma_microbench", "waves_per_simd": 1}
    points.append(kb.point(dict(p, compare="same MFMA count (6144)"), t["16x16x32 n"], t["16x16x16 n"],
                           labels=("6144 x 16x16x32 bf16", "6144 x 16x16x16 bf16"), claim="tie", original=True,
                           line=58))
    points.append(kb.point(dict(p, compare="same MACs (50.3 M)"), t["16x16x32 n"], t["16x16x16 2n"],
                           labels=("6144 x 16x16x32 bf16", "12288 x 16x16x16 bf16"), claim="a", original=True,
                           line=58, predicted_ratio=2.0))
    points.append(kb.point(dict(p, compare="same MACs (50.3 M)"), t["16x16x32 n"], t["32x32x16 n/2"],
                           labels=("6144 x 16x16x32 bf16", "3072 x 32x32x16 bf16"), claim="tie", original=False,
                           line=60))
    return {"points": points, "nops": nops,
            "finding": "one wave: pipe 16/32/16 cycles, VALU shadows 8/24/12 with exp 8 and mul 4 cycles; "
                       "see the value lines for the fit of max(pipe, X + 8e + 4m)"}

"""moe/grouped_lowprec.md §8, line 188 (E40 part; E26 needs the gpt-oss MXFP4 grouped training GEMMs, not here):
"Instruction trimming in the steady state pays where a gap between two MFMAs overflows its shadow; a loop-wide
demand ratio does not predict it. ... (field, E40) In a HIP loop at one wave per SIMD, SALU and VALU each took 4
issue cycles: a gap after a 16-cycle MFMA hid about three SALU or two VALU, SALU spread over the gaps cost 41% at a
1-cycle ratio of 0.375, and fillers bunched into one gap cost at every ratio measured. Price SALU at 4 cycles and
check each gap."

The arms: a HIP loop (mfma_fill.py, beside this file) of 16 independent v_mfma_f32_16x16x32_bf16 per iteration,
s_add_u32 (SALU) or v_add_u32 (VALU) fillers in the gaps, one asm block per iteration so the order is fixed; 256
workgroups of 256 threads (one wave per SIMD) or 512 threads (two waves per SIMD). r = filler issue cycles at
SALU 1 / VALU 4 over 16 x 12 shadow cycles, as E40 defines it. Ruler: kbcheck's graph timer on the whole kernel
(E40 read per-wave s_memtime; the relation is the same: time of the loop with fillers against without).
The loop's own counter (s_add, s_cmp, s_cbranch) sits in the gap after MFMA 15 in every arm alike."""
import os
import statistics
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import mfma_fill

META = {"order": "moe__grouped_lowprec__08_8_comparing_mx_with_tensorwise", "page": "moe/grouped_lowprec.md",
        "statements": [188]}
LINE = 188
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def spread(total):
    """total fillers as evenly as possible over the 16 gaps."""
    return [total // 16 + (1 if i < total % 16 else 0) for i in range(16)]


def bunched(total):
    return [total] + [0] * 15


VARIANTS = {
    "base": ("salu", [0] * 16),
    **{f"s_spread{t}": ("salu", spread(t)) for t in (16, 24, 32, 48, 64, 72, 96)},
    **{f"s_bunch{t}": ("salu", bunched(t)) for t in (24, 48, 72, 96)},
    **{f"v_spread{t}": ("valu", spread(t)) for t in (16, 24, 32, 48, 64)},
    "v_bunch8": ("valu", bunched(8)),
}


def r_of(name):
    kind, counts = VARIANTS[name]
    return sum(counts) * (1 if kind == "salu" else 4) / (16 * 12)


def place(name, waves, **more):
    kind, counts = VARIANTS[name]
    p = {"op": "mfma_filler_loop", "mfma": "v_mfma_f32_16x16x32_bf16", "mfma_per_iter": 16,
         "waves_per_simd": waves, "filler": kind, "fillers": sum(counts),
         "placement": "none" if not sum(counts) else ("one gap" if counts[1:] == [0] * 15 else "spread"),
         "r_1cycle": round(r_of(name), 4)}
    p.update(more)
    return p


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    loop = mfma_fill.Loop(VARIANTS)
    points = []
    finding = []
    for waves, block in ((1, 256), (2, 512)):
        names = list(VARIANTS) if waves == 1 else ["base", "s_spread48", "s_spread96", "s_bunch48", "s_bunch96",
                                                     "v_spread32", "v_spread48", "v_spread64"]
        arms = {n: loop.launcher(n, block) for n in names}
        if waves == 1:
            arms["base (copy)"] = loop.launcher("base", block)
        t = kb.time_arms(task, arms, rounds=16)
        base = t["base"]
        lab = lambda n: f"16 MFMA + {VARIANTS[n][0].upper()} x{sum(VARIANTS[n][1])} " + \
            ("in one gap" if VARIANTS[n][1][1:] == [0] * 15 and sum(VARIANTS[n][1]) else "spread over the gaps")
        if waves == 1:
            points.append(kb.point(place("base", 1), base, t["base (copy)"],
                                   labels=("16 MFMA, no filler", "16 MFMA, no filler (copy)"),
                                   control=True, line=LINE))
        # fillers spread over the gaps against none: free up to 3 SALU or 2 VALU per gap (E40), at 1 wave/SIMD
        for n in names:
            if n == "base" or not n.endswith(tuple("0123456789")) or "spread" not in n:
                continue
            kind, counts = VARIANTS[n]
            per_gap = max(counts)
            free = 3 if kind == "salu" else 2
            claim = ("tie" if per_gap <= free else "a") if waves == 1 else None
            points.append(kb.point(place(n, waves), base, t[n], labels=("16 MFMA, no filler", lab(n)),
                                   claim=claim, line=LINE))
        # bunched into one gap against the same count spread: bunched slower at every r (E40)
        for total in (24, 48, 72, 96):
            b, s = f"s_bunch{total}", f"s_spread{total}"
            if b in t and s in t:
                points.append(kb.point(place(b, waves, against="same count spread"), t[s], t[b],
                                       labels=(lab(s), lab(b)), claim="a" if waves == 1 else None, line=LINE))
        if waves == 1:
            # VALU bunched: 8 VALU in one gap against no filler (r=0.167)
            points.append(kb.point(place("v_bunch8", 1), base, t["v_bunch8"],
                                   labels=("16 MFMA, no filler", lab("v_bunch8")), claim="a", line=LINE))
        # SALU spread at r=0.375 (72 SALU): +40.58% (E40)
        cost = [100.0 * (x / y - 1.0) for x, y in zip(t["s_spread72"] if "s_spread72" in t else t["s_spread96"], base)]
        if "s_spread72" in t:
            points.append(kb.value(place("s_spread72", waves), cost, what="% slower than no filler", unit="%",
                                   claimed=40.58 if waves == 1 else None, line=LINE))
        # issue cost of one filler past saturation, in units of the base loop's time per MFMA (16 cycles: 4/16)
        per_mfma = [x / 16 for x in base]
        s_slope = [(x - y) / 48 / m for x, y, m in zip(t["s_spread96"], t["s_spread48"], per_mfma)]
        v_slope = [(x - y) / 16 / m for x, y, m in zip(t["v_spread64"], t["v_spread48"], per_mfma)]
        points.append(kb.value({**place("s_spread96", waves), "between": "48 and 96 SALU spread"}, s_slope,
                               what="added time per SALU / base time per MFMA", unit="MFMA",
                               claimed=0.25 if waves == 1 else None, line=LINE))
        points.append(kb.value({**place("v_spread64", waves), "between": "48 and 64 VALU spread"}, v_slope,
                               what="added time per VALU / base time per MFMA", unit="MFMA",
                               claimed=0.25 if waves == 1 else None, line=LINE))
        finding.append(f"{waves} wave/SIMD: base {statistics.median(base):.1f} us; " + ", ".join(
            f"{n} {100 * (statistics.median(t[n]) / statistics.median(base) - 1):+.1f}%" for n in names if n != "base"))
    return {"points": points, "finding": "; ".join(finding)}

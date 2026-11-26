"""split_kv.md, section 4, lines 183, 192 (E14, E55, E15):
183: "One workgroup per CU is a cliff, unless a second resident workgroup raises the CU's throughput. (E14) ...
configurations at <= 1.0 CTA/CU won 1-16% ...; every configuration just above 1.0 (1.09-1.31) lost 2.5-22% ...
Measure both sides of 1.0. Otherwise take the largest n_groups with rows x n_groups <= num_cu ..."
192: "The residency limit is a second cliff. (E15) Two resident CTAs per CU: 512 -> 528 CTAs was +3% work and +24% time."

E14/E15's kernel (a gather-bound speculative-decode MLA producer with n_groups) is not on this machine. The relation
is measured on the delivered FlyDSL dense MLA decode (fp8 KV, 96 heads; 111 KB of LDS, so ONE resident CTA per CU)
at fixed total work (same batch, same inputs): only the grid changes, the chunk size follows it (one chunk size for
all rows, the smallest whose chunk count fits the grid). Times are producer + combine (the call)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "attention__split_kv__04_4_grid_size_fill_the_cus_once_with_fat_w", "page": "attention/split_kv.md",
        "statements": [183, 192]}
BATCHES = (8, 32, 112)
FS = ("0.94", "1.0", "1.09", "1.25", "1.5", "2.0", "2.06", "3.0", "4.0")


def lab(f):
    return f"one chunk size, {round(float(f) * c.NCU)} CTAs ({f} per CU, 1 resident)"


def run():
    points = []
    t = c.task()
    for b in BATCHES:
        case = c.case_of(t, b)
        names = ["delivered"] + ["grid_f" + f.replace(".", "p") for f in FS]
        ks = c.gated(t, case, names)
        if b == 32:
            ks["grid again"] = ks["grid_f1p0"]
        tm = kb.time_kernels(t, case, ks, baseline=False)
        g = lambda f: tm["grid_f" + f.replace(".", "p")]
        for f in FS:  # the curve itself, for the map
            points.append(kb.value(c.place(b, ctas=round(float(f) * c.NCU)), g(f), what="call time, us",
                                   claimed=None, line=183))
        if b == 32:
            points.append(kb.point(c.place(b, ctas=256), tm["grid again"], g("1.0"),
                                   labels=(lab("1.0") + " again", lab("1.0")), control=True, line=183))
        for f in ("1.09", "1.25"):
            points.append(kb.point(c.place(b, ctas_above=round(float(f) * c.NCU)), g("1.0"), g(f),
                                   labels=(lab("1.0"), lab(f)), claim="a", original=False, line=183))
        points.append(kb.point(c.place(b), g("0.94"), g("1.09"), labels=(lab("0.94"), lab("1.09")), claim="a",
                               original=False, line=183))
        points.append(kb.point(c.place(b), g("2.0"), g("2.06"), labels=(lab("2.0"), lab("2.06")), claim="a",
                               original=False, line=192))
        r = c.delivered_rounds(b)
        if r != 1:
            points.append(kb.point(c.place(b), g("1.0"), tm["delivered"],
                                   labels=(lab("1.0"), f"one chunk size, {r * c.NCU} CTAs (delivered table)"),
                                   claim="a", original=False, line=183))
    return {"points": points,
            "finding": "grid sweep 0.94-4.0 CTA/CU at fixed work on the delivered dense fp8 MLA decode"}

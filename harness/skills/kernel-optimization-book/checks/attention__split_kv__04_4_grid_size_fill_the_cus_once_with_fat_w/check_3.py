"""split_kv.md, section 4, line 199 (E19, E20):
"Attribute grid shape only at fixed total work. (E19) A sequence-length sweep priced half-filled rounds at +11.6%;
(E20) at fixed total work, 1.5 -> 3.0 CTA/CU bought 0.4% while the combine got 32% slower. The objective is producer
plus combine."

E19/E20's kernel (a speculative-decode MLA producer, 2 resident CTAs per CU) is not on this machine. The relation
(at fixed work, doubling the CTAs per CU past a full fill buys the producer little and costs the combine) is measured
on the delivered FlyDSL dense MLA decode (fp8 KV, 96 heads, ONE resident CTA per CU) with whole rounds only: 256,
512, 768, 1024 CTAs (1/2/3/4 per CU) at the same batch and inputs. The producer is read from a variant without the
combine launch (nocomb_f*); the combine is the call minus the producer, paired by round."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "attention__split_kv__04_4_grid_size_fill_the_cus_once_with_fat_w", "page": "attention/split_kv.md",
        "statements": [199]}
BATCHES = (8, 32, 112)
FS = ("1.0", "2.0", "3.0", "4.0")


def run():
    points = []
    t = c.task()
    for b in BATCHES:
        case = c.case_of(t, b)
        ks = c.gated(t, case, ["delivered"] + ["grid_f" + f.replace(".", "p") for f in FS])
        ks.pop("delivered")
        for f in FS:
            n = "nocomb_f" + f.replace(".", "p")
            ks[n] = c.arm(n).run  # no output to check: the producer alone; its full arm passed above
        if b == 32:
            ks["grid again"] = ks["grid_f1p0"]
        tm = kb.time_kernels(t, case, ks, baseline=False)
        full = {f: tm["grid_f" + f.replace(".", "p")] for f in FS}
        prod = {f: tm["nocomb_f" + f.replace(".", "p")] for f in FS}
        comb = {f: [x - y for x, y in zip(full[f], prod[f])] for f in FS}
        for f in FS:
            ctas = round(float(f) * c.NCU)
            points.append(kb.value(c.place(b, ctas=ctas, part="producer"), prod[f], what="producer time, us",
                                   claimed=None, line=199))
            points.append(kb.value(c.place(b, ctas=ctas, part="combine"), comb[f],
                                   what="combine time (call - producer), us", claimed=None, line=199))
        if b == 32:
            points.append(kb.point(c.place(b, ctas=256), tm["grid again"], full["1.0"],
                                   labels=("producer+combine, 256 CTAs again", "producer+combine, 256 CTAs"),
                                   control=True, line=199))
        for lo, hi in (("1.0", "2.0"), ("2.0", "4.0")):
            nlo, nhi = round(float(lo) * c.NCU), round(float(hi) * c.NCU)
            points.append(kb.point(c.place(b, part="producer"), prod[lo], prod[hi],
                                   labels=(f"producer, {nlo} CTAs ({lo}/CU)", f"producer, {nhi} CTAs ({hi}/CU)"),
                                   claim="tie", original=False, line=199))
            if min(comb[lo]) > 0 and min(comb[hi]) > 0:  # a difference of two readings can dip below 0
                points.append(kb.point(c.place(b, part="combine"), comb[lo], comb[hi],
                                       labels=(f"combine of {nlo} partials", f"combine of {nhi} partials"),
                                       claim="a", original=False, line=199))
            points.append(kb.point(c.place(b, part="call"), full[lo], full[hi],
                                   labels=(f"producer+combine, {nlo} CTAs ({lo}/CU)",
                                           f"producer+combine, {nhi} CTAs ({hi}/CU)"),
                                   claim="a", original=False, line=199))
    return {"points": points,
            "finding": "producer and combine time apart at fixed work, 1/2/3/4 CTAs per CU (1 resident), "
                       "delivered dense fp8 MLA decode"}

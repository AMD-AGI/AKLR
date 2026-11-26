"""attention/split_kv.md §6 "Price the producer", line 237, second claim:

"Staging the bf16 partials in LDS and storing them 16 B per lane, contiguous across lanes, in place of 8 B per lane
into head rows 1 KB apart, took 0.8–3.4% off, every shape faster (§7's rule for gathers, applied to stores)." (E44)

E44's kernel is not here. The delivered FlyDSL DSA sparse-MLA decode (3011c94c) already stores its bf16 partials as
the statement's winner does: after its LDS wave merge, 16 lanes of a head write one 256 B run of the head's 1 KB
row, 16 B per lane, contiguous across lanes (4 head rows per instruction). The other arm, store8/, writes each lane's
16 B as two 8 B stores (8 B per lane per instruction, lanes 16 B apart): the same bytes and lines, twice the store
instructions. It is not E44's 'before' layout (that one also scattered lanes over head rows), so this measures the
store width and lane contiguity alone. Outputs of both arms are checked against the baseline.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as C

META = {"order": "attention__split_kv__06_6_price_the_producer", "page": "attention/split_kv.md",
        "statements": [237]}

NS = (8, 18, 48, 78, 128)


def run():
    t = C.task(NS)
    d, s8 = C.arm("delivered"), C.arm("store8")
    points = []
    for n in NS:
        case = C.case_of(t, n)
        a, b = kb.accuracy(t, d.run, case)["output"], kb.accuracy(t, s8.run, case)["output"]
        print(n, "delivered %.1f dB, store8 %.1f dB" % (a["snr_db"], b["snr_db"]), flush=True)
        if not (b["nonfinite_match"] and b["snr_db"] >= a["snr_db"] - 1.0):
            raise RuntimeError(f"store8 output wrong at {n} tokens")
        call = t.kernel_call(case)
        arms = {"16B": lambda: d.run(**call), "8B": lambda: s8.run(**call)}
        if n == 48:
            arms["16B again"] = lambda: d.run(**call)
        tm = kb.time_arms(t, arms, rounds=16)
        if n == 48:
            points.append(kb.point(C.place(48), tm["16B"], tm["16B again"],
                                   labels=("16 B partial stores", "16 B partial stores, second label"),
                                   control=True, line=237))
        points.append(kb.point(C.place(n), tm["16B"], tm["8B"],
                               labels=("partials 16 B per lane, contiguous across lanes",
                                       "partials 8 B per lane, two stores per 16 B"), claim="a", line=237))
        print(n, {k: round(kb.statistics.median(v), 2) for k, v in tm.items()}, flush=True)
    return {"points": points, "finding": "16 B lane-contiguous partial stores against 8 B per lane"}

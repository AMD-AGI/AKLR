"""attention/split_kv.md, section 2, line 101: "The poll: make the polled load atomic or volatile ... On E8's kernel keep
a nonzero sleep in the loop (E8: zero sleep widened the run-to-run spread to 10.2%); the bounded waits below poll with
an atomic and no sleep, and there s_sleep(8) took 1.0-1.6% more time and s_sleep(2) was within 0.3% (one run each,
E47)." (E8, E9, E47)

E47's kernel (16-head DSA decode) is not here. Measured on the delivered bounded-wait MLA decode (mla_decode_fwd_cprr,
5 x 128 heads), whose waiter polls the arrival word with an atomic OR of 0 and no sleep: the same kernel with
`s_sleep 2` / `s_sleep 8` first in the poll loop, at batch 6/24 (8/2 splits a row, 240 CTAs).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import common  # noqa: E402

META = {"order": "attention__split_kv__02_2_merging_producer_and_combine_a_persist", "page": "attention/split_kv.md",
        "statements": [101]}

SPLIT = {6: 8, 24: 2}


def run():
    t = common.task()
    nosleep = common.delivered()
    s2 = common.variant("poll_sleep2")
    s8 = common.variant("poll_sleep8")
    points = []
    for batch, ks in SPLIT.items():
        case = common.case_of(batch)
        ref = common.snr(t, nosleep, case)
        for r in (s2, s8):
            assert common.snr(t, r, case) >= ref - 0.5
        arms = {"none": nosleep, "s2": s2, "s8": s8}
        if batch == 6:
            arms["none2"] = nosleep
        times = kb.time_kernels(t, case, arms)
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch,
                 "n_indices": 7500 * batch, "rows": 5 * batch, "splits_per_row": ks}
        points.append(kb.point(place, times["none"], times["s8"],
                               labels=("bounded-wait poll, atomic, no sleep", "same poll with s_sleep 8"),
                               claim="a", line=101))
        points.append(kb.point(place, times["none"], times["s2"],
                               labels=("bounded-wait poll, atomic, no sleep", "same poll with s_sleep 2"),
                               claim="tie", line=101))
        for k, lab in (("none", "no sleep"), ("s8", "s_sleep 8")):
            points.append(kb.value(place, [kb.summary(times[k])["spread_pct"]],
                                   what=f"spread (max-min)/median of 16 rounds, poll {lab}", unit="%", line=101))
        if batch == 6:
            points.append(kb.point(place, times["none"], times["none2"],
                                   labels=("delivered", "delivered again"), control=True, line=101))
    return {"points": points, "finding": "s_sleep in the bounded-wait poll loop of the cprr MLA decode"}

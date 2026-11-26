"""attention/split_kv.md, section 2, "Opening window".

line 92: "Column length: the merged kernel opened for 2 <= n_groups <= 16 on one shared counter; the cap rests on one
shape ... (E6) 32 workgroups on one counter: +3.25%. (E43) ... 32 per row: -3.6% against producer + combine; 16:
-2.0%; 21-22: +0.7%."
line 86: "Residency: rows x n_groups <= num_cu. ... A stream limited to part of the CUs, or another kernel holding CUs,
breaks it ... use Bounded wait's arrival word, so that a broken assumption costs time, not a hung device or a wrong
answer." (E45)
line 65: "... one that gives up and writes anyway returns wrong results" (E45)

Kernel: the delivered bounded-wait MLA decode (mla_decode_fwd_cprr, 5 queries x 128 heads; 1 CTA per CU) with
MERGEKS raised to 15 (merged15; its arrival word holds at most 15 splits) against the same producer and split with a
combine launch (combine), at splits per row 8/12/15 on 10 rows (batch 2) and 8 (240 CTAs, resident) / 12 (360 CTAs >
256 CUs: residency broken) on 30 rows (batch 6). write_anyway: merged15 whose waiter, when its 2000-tick wait runs
out, merges its slice anyway instead of abandoning it. last_merges_all15: merged15 with WAIT_TICKS = 0 (the split that
completes the mask merges every slice), for line 116 (E46) at more splits than check_1 reaches.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import common  # noqa: E402

META = {"order": "attention__split_kv__02_2_merging_producer_and_combine_a_persist", "page": "attention/split_kv.md",
        "statements": [92, 86, 65, 116]}

PLACES = [(2, 8), (2, 12), (2, 15), (6, 8), (6, 12)]  # (batch, splits a row); (6, 8): mismatch counts only


def run():
    t = common.task()
    points, notes = [], []
    for batch, ks in PLACES:
        case = common.case_of(batch)
        merged = common.variant("merged15", {batch: ks})
        combine = common.variant("combine", {batch: ks})
        anyway = common.variant("write_anyway", {batch: ks})
        last = common.variant("last_merges_all15", {batch: ks})
        rows = 5 * batch
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch,
                 "n_indices": 7500 * batch, "rows": rows, "splits_per_row": ks, "ctas": rows * ks, "num_cu": 256}
        ref = common.snr(t, combine, case)
        s_m, s_l = common.snr(t, merged, case), common.snr(t, last, case)
        bad_c, worst_c = common.mismatches(t, merged, combine, case)
        bad_w, worst_w = common.mismatches(t, anyway, merged, case)
        notes.append(f"b{batch} ks{ks} ({rows * ks} CTAs): SNR combine {ref:.2f} / bounded merge {s_m:.2f} / "
                     f"last-merges-all {s_l:.2f} dB; bounded merge vs combine {bad_c} elements differ (max |d| "
                     f"{worst_c:.3g}); write-anyway vs bounded merge {bad_w} (max |d| {worst_w:.3g})")
        points.append(kb.value(place, [s_m], what="o SNR against the baseline, bounded-wait merge", unit="dB",
                               claimed=ref, tolerance_pct=1.0, line=86))
        points.append(kb.value(place, [bad_w], what="elements of o+lse differing bitwise from the bounded-wait merge, "
                               "waiter that times out merges anyway (4 calls, each after a call on other inputs)",
                               unit="elements", line=65))
        if s_m < ref - 0.5 or (batch, ks) == (6, 8):
            continue  # a wrong arm is not timed; batch 6 at 8 splits is the delivered kernel, timed in check_1
        arms = {"merged": merged, "combine": combine}
        if s_l >= ref - 0.5:
            arms["last"] = last
        if (batch, ks) == (2, 12):
            arms["merged_again"] = merged
        times = kb.time_kernels(t, case, arms)
        points.append(kb.point(place, times["merged"], times["combine"],
                               labels=(f"bounded-wait in-launch merge, {ks} splits a row",
                                       f"same producer ({ks} splits) + separate combine launch"),
                               claim=("a" if ks <= 16 and rows * ks <= 256 else None), line=92 if rows * ks <= 256
                               else 86))
        if "last" in times:
            points.append(kb.point(place, times["merged"], times["last"],
                                   labels=(f"bounded-wait in-launch merge, {ks} splits a row, each split its slice",
                                           "in-launch merge, last arrival merges all slices"),
                                   claim="a", line=116))
        if "merged_again" in times:
            points.append(kb.point(place, times["merged"], times["merged_again"],
                                   labels=("merged15", "merged15 again"), control=True, line=92))
    return {"points": points, "finding": "; ".join(notes)}

"""attention/split_kv.md, section 2, line 86, "Residency: rows x n_groups <= num_cu ..." (E45): where the bounded-wait
merge stops paying as the grid passes the 256 CUs.

The delivered bounded-wait MLA decode (mla_decode_fwd_cprr, 5 x 128 heads, 1 CTA per CU) with MERGEKS = 15 (merged15)
against the same producer and split with a combine launch (combine) and against the in-launch merge by the last
arrival (last_merges_all15), on 30 rows (batch 6) at 9 and 10 splits a row: 270 and 300 CTAs on 256 CUs (check_2 has
8 = 240 CTAs, resident, and 12 = 360).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import common  # noqa: E402

META = {"order": "attention__split_kv__02_2_merging_producer_and_combine_a_persist", "page": "attention/split_kv.md",
        "statements": [86, 116]}


def run():
    t = common.task()
    points, notes = [], []
    batch = 6
    case = common.case_of(batch)
    for ks in (9, 10):
        merged = common.variant("merged15", {batch: ks})
        combine = common.variant("combine", {batch: ks})
        last = common.variant("last_merges_all15", {batch: ks})
        ref = common.snr(t, combine, case)
        s_m, s_l = common.snr(t, merged, case), common.snr(t, last, case)
        notes.append(f"ks{ks}: SNR combine {ref:.2f} / bounded merge {s_m:.2f} / last-merges-all {s_l:.2f} dB")
        assert s_m >= ref - 0.5 and s_l >= ref - 0.5
        rows = 5 * batch
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch,
                 "n_indices": 7500 * batch, "rows": rows, "splits_per_row": ks, "ctas": rows * ks, "num_cu": 256}
        arms = {"merged": merged, "combine": combine, "last": last}
        if ks == 9:
            arms["merged_again"] = merged
        times = kb.time_kernels(t, case, arms)
        points.append(kb.point(place, times["merged"], times["combine"],
                               labels=(f"bounded-wait in-launch merge, {ks} splits a row",
                                       f"same producer ({ks} splits) + separate combine launch"),
                               claim="b", line=86))
        points.append(kb.point(place, times["merged"], times["last"],
                               labels=(f"bounded-wait in-launch merge, {ks} splits a row, each split its slice",
                                       "in-launch merge, last arrival merges all slices"),
                               claim=None, line=116))
        if ks == 9:
            points.append(kb.point(place, times["merged"], times["merged_again"],
                                   labels=("merged15", "merged15 again"), control=True, line=86))
    return {"points": points, "finding": "; ".join(notes)}

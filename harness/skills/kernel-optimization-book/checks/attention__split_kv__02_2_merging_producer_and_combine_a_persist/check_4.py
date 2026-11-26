"""attention/split_kv.md, section 2, line 73: "Write the partials and LSE as write-through stores that are visible
across XCDs (SC1 = aux value 16, device scope, is enough across XCDs; values 16 and 17 were both bitwise clean (E5).
... DLC (value 4) and SC0 give no cross-XCD visibility: with value 5 (SC0|DLC) the reader saw the same stale elements
as with no bits). ... read the partials and LSE with SC1 loads too ..." (E5, E53)

Measured on the delivered bounded-wait MLA decode (mla_decode_fwd_cprr, 5 x 128 heads), whose partial and LSE stores,
partial/LSE loads and the arrival word's first load all take the cache-policy value SC1: the same kernel with that
value 16 (delivered), 17, 5 and 0. Each is compared bitwise with the delivered kernel (the same merge arithmetic) on
the same inputs, 4 calls with different q_scale each, every call after one of the variant on other inputs (so a stale
partial holds other values), at batch 6/8/12/16/24 (8/6/4/3/2 splits a row); 16 against 17 is also timed.

Also counted at the same places (no timing):
line 99 (E7) "Bit-identical outputs": the delivered merge (aux 16) against the two-launch path, the aux=16 rows above.
line 108 "each share is merged by exactly one split, in split order, so the output bits do not depend on who merged":
the delivered kernel against last_merges_all (WAIT_TICKS = 0: the completing split merges every slice).
line 124 "A waiter reads its partners' maxima and sums after its wait, never before. A load issued ahead of the wait
returns the partner's stale words" (E50): its general form, a split that reads its partners' partials and LSE without
waiting for their arrival (no_wait: a waiter not complete at its first poll merges its slice at once).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import common  # noqa: E402

META = {"order": "attention__split_kv__02_2_merging_producer_and_combine_a_persist", "page": "attention/split_kv.md",
        "statements": [73, 99, 108, 124]}

SPLIT = {6: 8, 8: 6, 12: 4, 16: 3, 24: 2}


def run():
    t = common.task()
    combine = common.variant("combine")
    arms = {16: common.delivered(), 17: common.variant("sc1_sc0"), 5: common.variant("sc0_dlc"),
            0: common.variant("sc1_none")}
    last, nowait = common.variant("last_merges_all"), common.variant("no_wait")
    points, notes = [], []
    for batch, ks in SPLIT.items():
        case = common.case_of(batch)
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch,
                 "n_indices": 7500 * batch, "rows": 5 * batch, "splits_per_row": ks}
        bad, worst = common.mismatches(t, arms[16], combine, case)
        notes.append(f"b{batch} delivered merge vs two-launch: {bad} (max |d| {worst:.3g})")
        points.append(kb.value(place, [bad], what="elements of o+lse differing bitwise between the delivered "
                               "in-launch merge and the same producer + combine launch (4 calls)", unit="elements",
                               line=99))
        for aux, r in arms.items():
            bad, worst = common.mismatches(t, r, arms[16], case)  # aux 16 against itself: the run-to-run floor
            notes.append(f"b{batch} aux{aux}: {bad} (max |d| {worst:.3g})")
            points.append(kb.value(dict(place, aux=aux), [bad], what=f"elements of o+lse differing bitwise from the "
                                   f"delivered merge (aux 16, same arithmetic), partial/LSE stores and loads with "
                                   f"aux={aux} (4 calls, each after a call on other inputs)",
                                   unit="elements", line=73))
        bad, worst = common.mismatches(t, last, arms[16], case)
        notes.append(f"b{batch} last-merges-all vs per-split: {bad}")
        points.append(kb.value(place, [bad], what="elements of o+lse differing bitwise between each split merging its "
                               "slice and the completing split merging all slices (4 calls)", unit="elements",
                               line=108))
        bad, worst = common.mismatches(t, nowait, arms[16], case)
        notes.append(f"b{batch} no-wait: {bad} (max |d| {worst:.3g})")
        points.append(kb.value(place, [bad], what="elements of o+lse differing bitwise from the delivered merge when a "
                               "split merges without waiting for its partners (4 calls)", unit="elements", line=124))
    case = common.case_of(6)
    times = kb.time_kernels(t, case, {"16": arms[16], "17": arms[17], "16b": arms[16]})
    place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": 6, "splits_per_row": 8}
    points.append(kb.point(place, times["16"], times["17"], labels=("partials SC1 (aux 16)", "partials SC1|SC0 (aux 17)"),
                           claim="tie", line=73))
    points.append(kb.point(place, times["16"], times["16b"], labels=("aux 16", "aux 16 again"), control=True, line=73))
    return {"points": points, "finding": "; ".join(notes)}

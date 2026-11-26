"""attention/split_kv.md, section 2 "Merging producer and combine: a persistent, cooperative rendezvous".

line 65: "The merged form that paid has every producer workgroup of a row wait at a rendezvous and then share the
reduce. ... So every wait on another workgroup is bounded ..." (E45)
line 99: "*(field, E7)* Bit-identical outputs; -1.0% to -7.6% against two kernels" (E7)
line 116: "16-head DSA decode, each split merging a 1/S slice of the 512 output columns with a 2000-tick bound, against
the last split to arrive merging all of them: speedup 1.081-1.089 at 1 and 32 tokens (8 splits), level at 256 (1
split)" (E46, E48)
line 121: "64-head DSA decode ... 11.64 / 22.91 / 46.48 us against 13.94 / 23.89 / 46.94 for the two-launch kernel it
replaced" (E49)

The kernels of E7/E46/E49 are not on this machine. The relation is measured on the delivered kernel that implements
the same bounded-wait rendezvous (mla_decode_fwd_cprr, 5 queries x 128 heads, fp8 KV, aiter/mla/.../0f365b7665693aaf):
  merged      the delivered kernel: chunks of a row publish SC1 partials, set their bit in a launch-tagged arrival
              word, wait up to 2000 s_memrealtime ticks, and each merges its own 1/KS slice of the heads
  combine     the same producer and split with MERGEKS = 0: a second launch merges the partials
  last_merges_all  WAIT_TICKS = 0: every waiter abandons at once, the split completing the mask merges every slice
Places: batch 6/8/12/16/24 (rows = 5 x batch = 30..120 rows of 128 heads, KS = 8/6/4/3/2 splits, 240 CTAs each).
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb  # noqa: E402
import common  # noqa: E402

META = {"order": "attention__split_kv__02_2_merging_producer_and_combine_a_persist", "page": "attention/split_kv.md",
        "statements": [65, 99, 116, 121]}

SPLIT = {6: 8, 8: 6, 12: 4, 16: 3, 24: 2}


def run():
    t = common.task()
    merged = common.delivered()
    combine = common.variant("combine")
    last = common.variant("last_merges_all")
    points, notes = [], []
    for batch, ks in SPLIT.items():
        case = common.case_of(batch)
        ref = common.snr(t, merged, case)
        for name, r in (("combine", combine), ("last", last)):
            s = common.snr(t, r, case)
            notes.append(f"b{batch} {name} SNR {s:.2f} dB vs merged {ref:.2f}")
            assert s >= ref - 0.5, f"{name} wrong at batch {batch}: {s} dB against {ref}"
        arms = {"merged": merged, "combine": combine, "last": last}
        if batch == 6:
            arms["merged_again"] = merged
        times = kb.time_kernels(t, case, arms)
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch,
                 "n_indices": 7500 * batch, "rows": 5 * batch, "splits_per_row": ks, "ctas": 5 * batch * ks}
        points.append(kb.point(place, times["merged"], times["combine"],
                               labels=("bounded-wait in-launch merge, each split its slice",
                                       "same producer + separate combine launch"),
                               claim="a", original=False, line=65))
        points.append(kb.point(place, times["merged"], times["last"],
                               labels=("bounded-wait in-launch merge, each split its slice",
                                       "in-launch merge, last arrival merges all slices"),
                               claim="a", original=False, line=116))
        if batch == 6:
            points.append(kb.point(place, times["merged"], times["merged_again"],
                                   labels=("delivered merged", "delivered merged again"), control=True, line=65))
    return {"points": points, "finding": "; ".join(notes)}

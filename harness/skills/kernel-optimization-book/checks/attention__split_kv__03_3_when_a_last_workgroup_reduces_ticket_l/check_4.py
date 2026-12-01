"""attention/split_kv.md, section 3, lines 129 and 144 on a second kernel: is "the last workgroup to arrive merges
the whole row" slower than a separate combine launch, and where?

line 129 (E10): "Parallelism collapses. Only the last arrival knows all splits are in, so the reduce of a row runs in
one workgroup. With rows << CUs that drops one to two orders of magnitude of parallelism. ..."
line 144 (E10, E11): "The losses above are conditional. ..."

Kernel: the delivered FlyDSL MLA verify on a round-robin DCP shard (mla_decode_fwd_cprr, 5 queries x 128 heads, fp8
KV; aiter/mla/.../0f365b7665693aaf), copies of its decode_large.py with constants changed (taken from order
attention__split_kv__02's variants):
  cprr_last_merges_all15  MERGEKS = 15, WAIT_TICKS = 0: the splits of a row publish and set their bit in a
                          launch-tagged arrival word, no split waits, and the split completing the mask merges every
                          slice of the row (128 heads x 512 columns) in the same launch: a "last arrival merges" fold
  cprr_combine            MERGEKS = 0: the same producer split, the partials merged by a second (combine) launch
A row is (request, query): rows = 5 x batch. Places: batch 2 at 15 splits (10 rows, 150 CTAs), 6 at 8 (30 rows,
240), 12 at 4 (60, 240), 24 at 2 (120, 240): the splits per row the delivered table uses (15 for batch 2: the fold
build merges up to 15).
"""
import os
import sys

sys.path.insert(0, "/exp")
HERE = os.path.dirname(os.path.abspath(__file__))
import kbcheck as kb  # noqa: E402

META = {"order": "attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l", "page": "attention/split_kv.md",
        "statements": [129, 144]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/mla_decode_fwd_cprr_query_length5_n_heads128/0f365b7665693aaf.json"
SPLIT = {2: 15, 6: 8, 12: 4, 24: 2}
L_FOLD = "cprr: last split to arrive merges the whole row (128 heads x 512) in the launch, no wait"
L_COMB = "cprr: same producer + separate combine launch"


def run():
    task = kb.Task.of_file(TEMPLATE)
    fold = kb.load_dir(os.path.join(HERE, "cprr_last_merges_all15"))
    comb = kb.load_dir(os.path.join(HERE, "cprr_combine"))
    for mod in (fold, comb):
        mod.SPLIT.update(SPLIT)
    delivered = kb.load_impl(TEMPLATE).run
    points, notes = [], []
    for batch, ks in SPLIT.items():
        case = next(c for c in task.cases if c.split(",")[0] == f"batch={batch}")
        ref = kb.accuracy(task, delivered, case)["o"]["snr_db"]
        for name, r in (("fold", fold.run), ("combine", comb.run)):
            s = kb.accuracy(task, r, case)["o"]["snr_db"]
            assert s >= ref - 0.5, (batch, name, s, ref)   # held to the delivered kernel's own SNR
            notes.append(f"b{batch} {name} SNR {s:.1f} dB (delivered {ref:.1f})")
        arms = {"fold": fold.run, "combine": comb.run}
        if batch == 6:
            arms["combine_again"] = comb.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "mla_decode_fwd_cprr", "query_length": 5, "n_heads": 128, "batch": batch, "rows": 5 * batch,
                 "splits_per_row": ks, "ctas": 5 * batch * ks, "cus": 256}
        points.append(kb.point(place, t["combine"], t["fold"], labels=(L_COMB, L_FOLD), claim="a", line=129))
        if batch == 6:
            points.append(kb.point(place, t["combine"], t["combine_again"], labels=(L_COMB, L_COMB + " again"),
                                   control=True, line=129))
    return {"points": points, "finding": "; ".join(notes)}

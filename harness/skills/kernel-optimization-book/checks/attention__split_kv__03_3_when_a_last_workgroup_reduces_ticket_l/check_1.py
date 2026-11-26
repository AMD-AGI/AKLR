"""attention/split_kv.md, section 3 "When a 'last workgroup reduces' ticket loses".

line 129 (E10): "Parallelism collapses. Only the last arrival knows all splits are in, so the reduce of a row runs in
one workgroup. ... On a Triton split-K decode, whose reduce sat in the last arrival's branch ...: ~1 us (one memory
round trip) per loop iteration, ~9 us of tail against the ~3 us launch it removed, +79% to +510% even with a correct
release."
line 135 (E11): "The producer pays for the reduce. The reduce's live registers sit on the whole producer, and the tail
that the next launch used to overlap is now exposed. Without a fence: kernel +7% and +144%"
line 138 (E12, E13, E54): "No agent-scope fence in the epilogue. ... What the fences cost is their own latency,
microseconds each ... release 5.1 us + acquire 1.3 us, 3-4x the whole epilogue."

E10's kernels are here: sglang's shipping `_sparse_mla_split_k_kernel` + `_sparse_mla_reduce_kernel` are the
dsa_sparse_mla_decode baseline. tfold.py adds the "last CTA reduces" ticket fold of the same split kernel (see its
docstring) with a relaxed, a release and an acq_rel gpu-scope ticket. Op: 16 heads (one head block), top-k 2048,
fp8 KV, 65536 slots. Places: n_tokens 1/8/32/128 at the shipping split count (64/16/8/4 splits, rows = tokens = 1..128
against 256 CUs) and n_tokens 256 forced to 2 splits (rows >= CUs; the shipping launcher runs one fused launch there).
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb  # noqa: E402
import tfold  # noqa: E402

META = {"order": "attention__split_kv__03_3_when_a_last_workgroup_reduces_ticket_l", "page": "attention/split_kv.md",
        "statements": [129, 135, 138]}
T16 = ("/exp/aklr/aklr/plugins/sglang/layers/dsa_backend/impls/flydsl/"
       "dsa_sparse_mla_decode_n_heads16_kv_dim576_topk2048/087d92e54bd5df50.json")
PLACES = [(1, None), (8, None), (32, None), (128, None), (256, 2)]
L_PAIR = "split-K launch + separate reduce launch (sglang shipping pair)"
L_SPLIT = "split-K launch alone (no reduce; timing only)"
L_FOLD = {"fold_relaxed": "ticket fold, last CTA reduces, relaxed gpu-scope ticket (no fence)",
          "fold_release": "ticket fold, last CTA reduces, release ticket (agent-scope release fence)",
          "fold_acqrel": "ticket fold, last CTA reduces, acq_rel ticket (agent-scope release + acquire)"}


def _d(a, b):
    return [x - y for x, y in zip(a, b)]


def run():
    task = kb.Task(kb.schema_text(T16, workloads=[{"n_tokens": n, "n_slots": 65536} for n, _ in PLACES]))
    points, notes = [], []
    for (n, forced), case in zip(PLACES, task.cases):
        arms = {m: tfold.make_run(m, forced) for m in ("pair", "split_only", *L_FOLD)}
        ref = kb.accuracy(task, arms["pair"], case)["output"]["snr_db"]
        for m in L_FOLD:
            s = kb.accuracy(task, arms[m], case)["output"]["snr_db"]
            assert s >= 60.0, (n, m, s)   # the pair reproduces the baseline bitwise; the folds sum splits in another order
            notes.append(f"n{n} {m} SNR {s:.1f} dB (pair {ref})")
        if n == 32:
            arms["pair_again"] = arms["pair"]
        t = kb.time_kernels(task, case, arms)
        ks = forced or tfold.splits_of(n)[0]
        place = {"op": "dsa_sparse_mla_decode", "n_heads": 16, "topk": 2048, "n_tokens": n, "splits": ks,
                 "rows": n, "ctas": n * ks, "cus": 256}
        orig = forced is None
        for m in ("fold_relaxed", "fold_release"):
            points.append(kb.point(place, t["pair"], t[m], labels=(L_PAIR, L_FOLD[m]), claim="a" if n < 256 else None,
                                   original=orig, line=129))
        points.append(kb.point(place, t["split_only"], t["fold_relaxed"], labels=(L_SPLIT, L_FOLD["fold_relaxed"]),
                               claim="a", original=False, line=135))
        points.append(kb.point(place, t["fold_relaxed"], t["fold_release"],
                               labels=(L_FOLD["fold_relaxed"], L_FOLD["fold_release"]), claim="a", line=138))
        points.append(kb.point(place, t["fold_relaxed"], t["fold_acqrel"],
                               labels=(L_FOLD["fold_relaxed"], L_FOLD["fold_acqrel"]), claim="a", line=138))
        points.append(kb.value(dict(place, what="fold tail"), _d(t["fold_relaxed"], t["split_only"]),
                               what="fold (relaxed) minus split launch alone, us: the reduce tail on the producer",
                               line=129))
        points.append(kb.value(dict(place, what="reduce launch"), _d(t["pair"], t["split_only"]),
                               what="pair minus split launch alone, us: the separate reduce launch", line=129))
        points.append(kb.value(dict(place, what="release fence"), _d(t["fold_release"], t["fold_relaxed"]),
                               what="release ticket minus relaxed ticket, us", line=138))
        points.append(kb.value(dict(place, what="acquire fence"), _d(t["fold_acqrel"], t["fold_release"]),
                               what="acq_rel ticket minus release ticket, us", line=138))
        if n == 32:
            points.append(kb.point(place, t["pair"], t["pair_again"], labels=(L_PAIR, L_PAIR + " again"),
                                   control=True, line=129))
    notes.append(f"VGPRs/spills per compiled split kernel {tfold.compiled_regs('split')}, "
                 f"fold kernel {tfold.compiled_regs('fold')}")
    return {"points": points, "finding": "; ".join(notes)}

"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", line 136 (E10):
"- *(field, E10)* The per-wave slots beat the same kernel's launch-tagged counter (compare-and-swap) by 1.3-9.5% at
m=32, 64 and 128 (N=2048, K=7168)."

Arms, one builder (n2048_arms/ = delivered gemm_n2048_k7168/7e5f4576d129c6d7, whose _compile_skw_sk has a `counter`
knob; the delivered kernel itself picks the counter at m 21-224 and the slots at m 14, 35):
  per-wave tag slots: each wave stores its 64-bit launch tag into its own slot after its planes, waits, reads S slots
  tagged counter: one 64-bit word per (tile, wave) = tag56 << 8 | arrivals; a stale word reset by compare-and-swap
    against its value at kernel start, then one atomic add; the wave that sees S-1 arrivals folds
  CAS-loop counter (n2048_casloop/, a copy with one more arrival): the same tagged word, but lane 0 arrives by a
    compare-and-swap chain (expect the word read at kernel start; write tag|1 over a stale word, else word + 1; on a
    failed swap retry with the returned value, S + 1 tries unrolled); the wave whose swap wrote tag|S folds
Same tiles, split, placement and fold. Places: m=32, 64, 128 (the evidence's configs, from gemm_n2048_k7168/2a72...),
m=16, and m=56, 126 with the configs of the delivered kernel that elected the counter there.
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k7168/2a721151661b6ac1.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [136]}
SNR_MIN = 45.0

PLACES = {  # m -> (W, TM, TN, S, R)
    16: (1, 16, 32, 4, 6),
    32: (1, 32, 32, 4, 6),
    56: (2, 64, 32, 4, 3),
    64: (2, 64, 32, 4, 3),
    126: (4, 64, 64, 4, 2),
    128: (2, 64, 64, 4, 3),
}
SLOTS = "per-wave tag slots (split 4)"
CTR = "tagged counter, CAS reset + atomic add (split 4)"
CASLOOP = "tagged counter, compare-and-swap chain (split 4)"


def run():
    mod = kb.load_dir(os.path.join(HERE, "n2048_arms"))
    cas = kb.load_dir(os.path.join(HERE, "n2048_casloop"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        cfg = PLACES[m]
        arms = {"slots": mod.make_run(m, cfg), "counter": mod.make_run(m, cfg, counter=True),
                "casloop": cas.make_run(m, cfg, counter=True, mode="casloop")}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            assert snr >= SNR_MIN, (case, label, snr)
        if m == 64:
            arms["slots (copy)"] = arms["slots"]
        t = kb.time_kernels(task, case, arms)
        W, TM, TN, S, R = cfg
        place = {"op": "gemm", "n": 2048, "k": 7168, "m": m, "tile": f"{TM}x{TN}", "waves": W, "split": S,
                 "workgroups": ((m + TM - 1) // TM) * (2048 // TN) * S}
        claim = "a" if m in (32, 64, 128) else None
        points.append(kb.point(place, t["slots"], t["counter"], labels=(SLOTS, CTR), claim=claim,
                               original=m in (32, 64, 128), line=136))
        points.append(kb.point(place, t["slots"], t["casloop"], labels=(SLOTS, CASLOOP), claim=claim,
                               original=m in (32, 64, 128), line=136))
        if m == 64:
            points.append(kb.point(place, t["slots"], t["slots (copy)"], labels=(SLOTS, SLOTS + " (copy)"),
                                   control=True, line=136))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "per-wave tag slots against the same kernel's tagged counter arrival, N=2048 K=7168 m 16-128"}

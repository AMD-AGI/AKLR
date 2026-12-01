"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", lines 138 (E14), 143 (E13) and
164 (E15), on the delivered N=64 K=4096 split-K fold (gemm_n64_k4096/1ceb094e60e8e93a; n64_arms/ adds a factory, the
counter spacing as a parameter and timing-only arms; at mode "full" and spacing 256 B it is the delivered build):
138 "- **At m 1024-4096 the arrival costs as much as the reads** (counter forms, timing-only arms). *(field, E14)* At
    N=64, K=4096, m=4096 (split 4): partials alone 8.05 us, with `sc0 sc1` stores, `vmcnt(0)` and barrier 8.18, with
    the counter round trip 9.38, with the fold 10.29. ..."
143 "- **Spacing tiles' counters apart helped one kernel's reset-then-add counter, not a plain add; ...** *(field, E13)*
    At N=64, m=4096, tiles' counters 8 B apart read 10.42 us, and 64, 128 and 256 B apart 10.08, 10.10 and 10.05 ..."
164 "- *(field, E15)* At M 512-4096 on narrow N ... At N=64, K=4096, m=4096 (reset counter, split 4 ...: +1.9% at that
    size ...) ... It lost at ... N=64 at m=1024 ...; at N=64, m=2048 it stayed within the machine's drift"
Arms:
  full fold        split 4 over workgroups (64-row tiles, 64 x 4 = 256 workgroups at m=4096), tagged counter
                   (CAS reset of a stale word + atomic add), the last arriver folds in split order; counters 256 B apart
  counter, own     as full, but the last arriver writes its own partial, no partner plane read (timing only)
  store + wait     planes stored, s_waitcnt vmcnt(0) + barrier, no counter; split 0 writes its own partial (timing only)
  partials only    no scratch store; split 0 writes its own partial (timing only)
  full fold, counters 8 B / 64 B apart
  unsplit          the delivered whole-K builder with its largest bucket's config (32x16 tiles, 4 waves), as served
                   at m 1025-2048; at m=1024 its m-1024 config
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n64_k4096/1ceb094e60e8e93a.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [138, 143, 164]}
SNR_MIN = 45.0
GEMM_CFG = {1024: (16, 16, 128, 8, 2, 5), 2048: (32, 16, 64, 4, 4, 11), 4096: (32, 16, 64, 4, 4, 11),
            8192: (32, 16, 64, 4, 4, 11)}
LADDER = (2048, 4096)
STRIDES = (2048, 4096)
FULL = "split 4, tagged counter (CAS reset + add), fold; counters 256 B apart"
UNSPLIT = "unsplit, whole K per workgroup (KW waves split K in the workgroup)"


def run():
    mod = kb.load_dir(os.path.join(HERE, "n64_arms"))
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 64, "k": 4096}, workloads=[{"m": m} for m in GEMM_CFG]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        arms = {"full": mod.make_run(m, "fold"), "unsplit": mod.make_run(m, "gemm", cfg=GEMM_CFG[m])}
        if m in LADDER:
            for mode in ("counter", "store", "partials"):
                arms[mode] = mod.make_run(m, "fold", mode=mode)
        if m in STRIDES:
            for st in (8, 64):
                arms[f"stride{st}"] = mod.make_run(m, "fold", stride=st)
        for label, fn in arms.items():
            if label in ("counter", "store", "partials"):
                continue  # wrong output by design
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            assert snr >= SNR_MIN, (case, label, snr)
        if m == 4096:
            arms["full (copy)"] = arms["full"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 64, "k": 4096, "m": m, "split": 4, "fold_tiles": m // 64,
                 "fold_workgroups": m // 64 * 4}
        claim164 = {4096: "a", 1024: "b"}.get(m)
        points.append(kb.point(place, t["full"], t["unsplit"], labels=(FULL, UNSPLIT), claim=claim164,
                               original=m in (1024, 2048, 4096), line=164))
        if m == 4096:
            points.append(kb.point(place, t["full"], t["full (copy)"], labels=(FULL, FULL + " (copy)"),
                                   control=True, line=164))
        if m in LADDER:
            P, S_, C = ("partials only, split 0 writes", "planes stored + vmcnt(0) + barrier, no counter",
                        "counter round trip, folder writes its own partial")
            points.append(kb.point(place, t["partials"], t["store"], labels=(P, S_), line=138, original=m == 4096))
            points.append(kb.point(place, t["store"], t["counter"], labels=(S_, C), line=138, original=m == 4096))
            points.append(kb.point(place, t["counter"], t["full"], labels=(C, FULL), line=138, original=m == 4096))
            points.append(kb.value(place, [c - s for c, s in zip(t["counter"], t["store"])],
                                   what="arrival cost: counter round trip minus store+wait, per round", line=138))
            points.append(kb.value(place, [f - c for f, c in zip(t["full"], t["counter"])],
                                   what="peer-read cost: full fold minus counter-own, per round", line=138))
        if m in STRIDES:
            for st in (8, 64):
                points.append(kb.point(place, t["full"], t[f"stride{st}"],
                                       labels=(FULL, f"split 4, tagged counter, fold; counters {st} B apart"),
                                       claim="a" if st == 8 else "tie", original=m == 4096, line=143))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "N=64 K=4096 counter fold: arrival ladder, counter spacing and split vs unsplit at m 1024-8192"}

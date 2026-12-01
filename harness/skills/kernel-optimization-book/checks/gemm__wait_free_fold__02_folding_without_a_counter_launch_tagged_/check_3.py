"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", lines 127, 131 (E9) and 101:
127 "- **Keep the `vmcnt(0)` between the publication and the reads:** without it no split is guaranteed to see every
    tag. *(field, E9)* On the per-element form no arm timed its removal alone: ..."
131 "- **At m 64-128, most of what the fold costs is the peer reads.** *(field, E9)* On the per-element form at m=64
    (8x16 tiles), the full fold read 4.740 us against 4.397 with the store and its wait but no peer reads, and 4.419
    without the scratch store; at m=128 ... 5.708 against 4.708 and 4.487. In the tuning run's final kernel ... the
    store, wait and peer reads together cost about 0.04 us at m=64 and 0.62 us at m=128."
101 "- The split whose stores are acknowledged last must see every other split's tag, which rests on each split reading
    only after its own `vmcnt(0)`. ... none forced the worst interleaving."

E9's kernel (per-element slots, N=128 K=6144) is not on this machine. The relation is measured on the delivered
per-wave-slot kernel N=2048 K=7168 (n2048_arms/, split 4), with the same ladder of arms as E9:
  full fold                   delivered build
  no vmcnt(0) before the tag reads   the one s_waitcnt vmcnt(0) between the tag store and the tag loads removed
                              (ISA checked: one s_waitcnt fewer, nothing else)
  store + wait, no peer reads planes, tag, both waits and the tag check kept; the folding wave writes its own split's
                              sum instead of loading its partners' planes (wrong output by design, timing only)
  no scratch store            no plane store, no tag: split 0 writes its own sum (wrong by design, timing only)
Correctness of the no-wait arm: 600 calls per m with the output NaN-filled and the scratch filled with 0xFF bytes
(NaN partials, tags no launch has) before each call,
half of them alternating with a call on a second stream; a call is wrong if any output element differs bitwise from
the full fold's (the fold adds in split order, so the bytes are fixed).
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n2048_k7168/2a721151661b6ac1.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [101, 127, 131]}
SNR_MIN = 45.0
PLACES = {16: (1, 16, 32, 4, 6), 64: (2, 64, 32, 4, 3), 128: (2, 64, 64, 4, 3)}
FULL = "full fold (per-wave tag slots)"
NOWAIT = "no vmcnt(0) between tag store and tag reads"
NOPEER = "store + wait + tag check, no peer plane reads"
NOSTORE = "no scratch store, no tag (partials only)"
CALLS = 600


def wrong_calls(fn, ref, a, b, torch):
    """Calls (of CALLS) whose output differs from ref anywhere; NaN prefill shows unwritten tiles."""
    side = torch.cuda.Stream()
    out2 = torch.empty_like(ref)
    bad = 0
    for i in range(CALLS):
        out = torch.full_like(ref, float("nan"))
        fn(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
        if i % 2:
            with torch.cuda.stream(side):
                fn(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out2)
        torch.cuda.synchronize()
        bad += int(not torch.equal(out.view(torch.int16), ref.view(torch.int16)))
    return bad


def run():
    import torch

    mod = kb.load_dir(os.path.join(HERE, "n2048_arms"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        cfg = PLACES[m]
        W, TM, TN, S, R = cfg
        arms = {"full": mod.make_run(m, cfg), "nowait": mod.make_run(m, cfg, mode="nowait"),
                "nopeer": mod.make_run(m, cfg, mode="nopeer"), "nostore": mod.make_run(m, cfg, mode="nostore")}
        for label in ("full", "nowait"):
            snr = kb.accuracy(task, arms[label], case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            # the arm without the wait may lose the race (that is what is counted below): only the full fold is held
            assert snr >= SNR_MIN or label == "nowait", (case, label, snr)
        place = {"op": "gemm", "n": 2048, "k": 7168, "m": m, "tile": f"{TM}x{TN}", "waves": W, "split": S,
                 "workgroups": ((m + TM - 1) // TM) * (2048 // TN) * S, "form": "per-wave tag slots"}
        # correctness of the arm without the wait (and of the full fold, as the control)
        kb.take_gpu()
        g = torch.Generator(device="cuda").manual_seed(m)
        a = torch.randn(m, 7168, device="cuda", dtype=torch.bfloat16, generator=g)
        b = torch.randn(2048, 7168, device="cuda", dtype=torch.bfloat16, generator=g)
        ref = torch.empty(m, 2048, device="cuda", dtype=torch.bfloat16)
        arms["full"](a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=ref)
        torch.cuda.synchronize()
        for label, what in (("full", FULL), ("nowait", NOWAIT)):
            fn = mod.make_run(m, cfg, mode=label, ws_fill=0xFF)
            points.append(kb.value({**place, "arm": what, "scratch": "0xFF bytes before each call"}, [wrong_calls(fn, ref, a, b, torch)],
                                   what=f"wrong calls of {CALLS} (NaN-prefilled output, bitwise)", unit="calls",
                                   line=127))
        del a, b, ref
        t = kb.time_kernels(task, case, {**arms, "full (copy)": arms["full"]})
        points.append(kb.point(place, t["full"], t["full (copy)"], labels=(FULL, FULL + " (copy)"), control=True,
                               line=131))
        points.append(kb.point(place, t["full"], t["nowait"], labels=(FULL, NOWAIT), line=127))
        points.append(kb.point(place, t["nopeer"], t["full"], labels=(NOPEER, FULL),
                               claim="a" if m in (64, 128) else None, line=131))
        points.append(kb.point(place, t["nostore"], t["nopeer"], labels=(NOSTORE, NOPEER), line=131))
        points.append(kb.point(place, t["nostore"], t["full"], labels=(NOSTORE, FULL), line=131))
        points.append(kb.value(place, [f - n for f, n in zip(t["full"], t["nostore"])],
                               what="fold cost: full fold minus partials only, per round", line=131))
        points.append(kb.value(place, [f - n for f, n in zip(t["full"], t["nopeer"])],
                               what="peer-read cost: full fold minus no-peer-reads arm, per round", line=131))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "fold-cost ladder (E9's arms) and the vmcnt(0) removal on the per-wave tag-slot fold, N=2048 K=7168"}

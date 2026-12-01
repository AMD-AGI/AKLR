"""gemm/wait_free_fold.md, section "Folding without a counter: launch-tagged slots", lines 127 and 131 (E9) on the
per-element form, the form E9 measured (its own kernel, N=128 K=6144, is not on this machine):
127 "- **Keep the `vmcnt(0)` between the publication and the reads:** without it no split is guaranteed to see every
    tag. ..."
131 "- **At m 64-128, most of what the fold costs is the peer reads.** *(field, E9)* ... the full fold read 4.740 us
    against 4.397 with the store and its wait but no peer reads, and 4.419 without the scratch store ..."

Arms on the delivered N=384 K=7168 per-element tagged-slot split (n384_arms/, split 4, 32x64 tiles, 2 x 3 tiles per
XCD), E9's ladder:
  full fold                    delivered build
  no vmcnt(0) before the reads the one s_waitcnt vmcnt(0) between the slot stores and the partner slot loads removed
  store + wait, no peer reads  slots stored with their tags, the wait kept, no partner slot read, split 0 writes its
                               own sum (wrong output by design, timing only)
  no scratch store             no slot store, no wait, split 0 writes its own sum (wrong by design, timing only)
Places: m=64 (16x64 tiles, 96 workgroups), m=256 (the delivered config, 192 workgroups), m=512 (384 workgroups).
Correctness of the no-wait arm (and of the full fold: a 16 B slot read half written would fold a NaN partial):
600 calls per m, output NaN-filled and scratch filled with 0xFF bytes before each, half alternating with a call on a
second stream; a call is wrong if any element differs bitwise from the full fold's output.
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n384_k7168/f6d4b839f507a44f.json"
META = {"order": "gemm__wait_free_fold__02_folding_without_a_counter_launch_tagged_",
        "page": "gemm/wait_free_fold.md", "statements": [101, 127, 131]}
SNR_MIN = 45.0
PLACES = {64: (4, 16, 64, 4, 2, 5, 4, 4), 256: (4, 32, 64, 4, 2, 5, 4, 8), 512: (4, 32, 64, 4, 2, 5, 4, 16)}
FULL = "full fold (per-element tagged slots)"
NOWAIT = "no vmcnt(0) between slot stores and partner loads"
NOPEER = "store + wait, no partner slot reads"
NOSTORE = "no scratch store (partials only)"
CALLS = 600


def wrong_calls(fn, ref, a, b, torch):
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

    mod = kb.load_dir(os.path.join(HERE, "n384_arms"))
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in PLACES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        cfg = PLACES[m]
        arms = {mode: mod.make_run(m, "split", cfg, mode=mode) for mode in ("full", "nowait", "nopeer", "nostore")}
        for label in ("full", "nowait"):
            snr = kb.accuracy(task, arms[label], case)["out"]["snr_db"]
            acc[f"{case} {label}"] = round(snr, 1)
            # the arm without the wait may lose the race (that is what is counted below): only the full fold is held
            assert snr >= SNR_MIN or label == "nowait", (case, label, snr)
        W, TM, TN, S, R, ROT, XG, MT = cfg
        place = {"op": "gemm", "n": 384, "k": 7168, "m": m, "tile": f"{TM}x{TN}", "split": S,
                 "workgroups": MT * 384 // TN * S, "form": "per-element tagged slots"}
        kb.take_gpu()
        g = torch.Generator(device="cuda").manual_seed(m)
        a = torch.randn(m, 7168, device="cuda", dtype=torch.bfloat16, generator=g)
        b = torch.randn(384, 7168, device="cuda", dtype=torch.bfloat16, generator=g)
        ref = torch.empty(m, 384, device="cuda", dtype=torch.bfloat16)
        arms["full"](a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=ref)
        torch.cuda.synchronize()
        for label, what in (("full", FULL), ("nowait", NOWAIT)):
            fn = mod.make_run(m, "split", cfg, mode=label, ws_fill=0xFF)
            points.append(kb.value({**place, "arm": what, "scratch": "0xFF bytes before each call"}, [wrong_calls(fn, ref, a, b, torch)],
                                   what=f"wrong calls of {CALLS} (NaN-prefilled output, bitwise)", unit="calls",
                                   line=127))
        del a, b, ref
        t = kb.time_kernels(task, case, {**arms, "full (copy)": arms["full"]})
        points.append(kb.point(place, t["full"], t["full (copy)"], labels=(FULL, FULL + " (copy)"), control=True,
                               line=131))
        points.append(kb.point(place, t["full"], t["nowait"], labels=(FULL, NOWAIT), line=127))
        points.append(kb.point(place, t["nopeer"], t["full"], labels=(NOPEER, FULL), claim="a", line=131))
        points.append(kb.point(place, t["nostore"], t["nopeer"], labels=(NOSTORE, NOPEER), line=131))
        points.append(kb.point(place, t["nostore"], t["full"], labels=(NOSTORE, FULL), line=131))
        points.append(kb.value(place, [f - n for f, n in zip(t["full"], t["nostore"])],
                               what="fold cost: full fold minus partials only, per round", line=131))
        points.append(kb.value(place, [f - n for f, n in zip(t["full"], t["nopeer"])],
                               what="peer-read cost: full fold minus no-peer-reads arm, per round", line=131))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "fold-cost ladder (E9's arms) and the vmcnt(0) removal on the per-element tagged-slot fold, N=384 K=7168"}

"""cases/fp8_paged_mqa_logits.md, section Counter-signals.

L41 "Batch 1 has the thinnest margin: 1.046-1.110 over its nine pool sizes in one run (E5). In a run of the kernel
     this one replaced, the size at 111670 pages read 1.024 (E2). Which batch-1 sizes clear the bar depends on the run."
L74 "Pool size. ... a larger pool gives each page its own descriptor, which a comment in the source puts at about 4 %
     at batch 1 (not measured with the ruler of § Result). The 262,144-page sizes take that path."
L77 "A number from another ruler. ... batch 1, 2 and 4 as 1.7x, 2.1x and 2.2x faster than aiter on another timer of
     CUDA-graph replays (E3); the lower bounds of an earlier run ... were 1.041-1.101, 1.211-1.284 and 1.272-1.372 (E1)."

Arms: the delivered kernel (db2a94175bd6e1d0, small-batch body at batch <= 4), aiter's deepgemm_fp8_paged_mqa_logits
(the baseline), and perpage_desc/: the delivered source with `_key_pool` forced to one buffer descriptor per page at
every pool size (the path pools above 254,200 pages take), so the descriptor cost is read at the same pool.
For L77 a warm-cache ruler is built inside AKLR's: an arm making two calls back to back in one reading (the flush
comes only before the first), minus the one-call arm of the same round, is the time of a call whose keys were just
read (warm in MALL: one batch-1..4 call reads 35-140 MB of keys).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "cases__fp8_paged_mqa_logits__01_counter_signals", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [41, 74, 77]}
T = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/fp8_paged_mqa_logits_page_size64_n_heads64/db2a94175bd6e1d0.json"
HERE = Path(__file__).resolve().parent
W = 4097


def wl(b, p):
    return {"batch": b, "n_pages": p, "max_blocks": W, "max_seq_len": 64 * W}


def place(b, p, **kw):
    return {"op": "fp8_paged_mqa_logits", "n_heads": 64, "batch": b, "n_pages": p, "max_blocks": W,
            "context": "full", **kw}


def run():
    kernel = kb.load_impl(T)
    perpage = kb.load_dir(HERE / "perpage_desc")
    # (batch, pool, which extra arms)
    places = [(1, 105428, ""), (1, 111670, "pw"), (1, 123163, "p"), (1, 262144, ""),
              (2, 111670, "w"), (4, 111670, "pw"), (16, 111670, "p")]
    task = kb.Task(kb.schema_text(T, workloads=[wl(b, p) for b, p, _ in places]))
    points, acc = [], {}
    for b, p, extra in places:
        case = kb.case_id(wl(b, p))  # by name: the task's case order is its own
        acc[case] = {"kernel": kb.accuracy(task, kernel.run, case)["logits"]["snr_db"]}
        if "p" in extra:
            acc[case]["perpage"] = kb.accuracy(task, perpage.run, case)["logits"]["snr_db"]
        for name, snr in acc[case].items():
            assert snr > 30, (case, name, snr)  # the page's own bound: SQNR 30 dB against the reference
        call = task.kernel_call(case)
        call2 = task.kernel_call(case)
        api, base = task.api_call(case), task.contract.baseline.baseline
        arms = {"kernel": lambda: kernel.run(**call), "aiter": lambda: base(**api),
                "aiter, same tensors": lambda: base(**call)}
        if "p" in extra:
            arms["perpage"] = lambda: perpage.run(**call)
        if "w" in extra:
            def k2():
                kernel.run(**call); kernel.run(**call)

            def a2():
                base(**api); base(**api)
            arms["kernel x2"], arms["aiter x2"] = k2, a2
        if (b, p) == (1, 111670):
            arms["kernel (copy)"] = lambda: kernel.run(**call)
            arms["kernel, other tensors"] = lambda: kernel.run(**call2)
        t = kb.time_arms(task, arms)
        orig = p in (105428, 111670, 123163) or b in (2, 4)
        # L41 / L77 cold ruler: the delivered kernel against aiter (E5's ruler; the statement says the kernel wins)
        points.append(kb.point(place(b, p), t["kernel"], t["aiter"],
                               labels=("small-batch body, one pool descriptor" if b <= 4 else "slice body",
                                       "aiter deepgemm_fp8_paged_mqa_logits"),
                               claim="a", original=orig, line=41 if b == 1 else 77))
        # the same comparison with aiter reading the kernel's own tensors (same pool and table addresses)
        points.append(kb.point(place(b, p, tensors="shared by both arms"), t["kernel"], t["aiter, same tensors"],
                               labels=("small-batch body, one pool descriptor" if b <= 4 else "slice body",
                                       "aiter deepgemm_fp8_paged_mqa_logits"),
                               claim="a", original=False, line=41 if b == 1 else 77))
        if b in (1, 2, 4) and p == 111670:
            points.append(kb.point(place(b, p), t["kernel"], t["aiter"],
                                   labels=("small-batch body, one pool descriptor", "aiter deepgemm_fp8_paged_mqa_logits"),
                                   claim="a", original=True, line=77))
        if "p" in extra:
            points.append(kb.point(place(b, p), t["kernel"], t["perpage"],
                                   labels=("one buffer descriptor over the pool", "one buffer descriptor per page"),
                                   claim="a", original=(b == 1), line=74))
        if "w" in extra:
            warm_k = [x2 - x1 for x1, x2 in zip(t["kernel"], t["kernel x2"])]
            warm_a = [x2 - x1 for x1, x2 in zip(t["aiter"], t["aiter x2"])]
            claimed = {1: 1.7, 2: 2.1, 4: 2.2}[b]
            points.append(kb.value(place(b, p, ruler="second call of two, keys just read (warm MALL)"),
                                   [a / k for a, k in zip(warm_a, warm_k)],
                                   what="aiter / kernel time, warm second call", claimed=claimed, unit="x",
                                   original=True, line=77))
            points.append(kb.value(place(b, p, ruler="second call of two"), warm_k, what="kernel warm call time",
                                   line=77))
            points.append(kb.value(place(b, p, ruler="second call of two"), warm_a, what="aiter warm call time",
                                   line=77))
        if (b, p) == (1, 111670):
            points.append(kb.point(place(b, p), t["kernel"], t["kernel (copy)"],
                                   labels=("small-batch body", "small-batch body (copy)"), control=True, line=41))
            # the floor that AKLR's ruler adds by giving each arm tensors of its own: same kernel, other allocation
            points.append(kb.point(place(b, p, tensors="two allocations"), t["kernel"], t["kernel, other tensors"],
                                   labels=("small-batch body, tensors A", "small-batch body, tensors B"),
                                   line=41))
    return {"points": points, "accuracy_snr_db": acc,
            "finding": "kernel/aiter speedup at batch 1, 2, 4, 16 on AKLR's flushed graph ruler, the per-page "
                       "descriptor's cost at the same pool, and the speedup on a warm second call"}

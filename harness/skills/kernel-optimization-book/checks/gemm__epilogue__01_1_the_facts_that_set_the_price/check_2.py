"""gemm/epilogue.md, section 1 "The facts that set the price", line 56 (E6, E49):

  "At the power cap, an in-process wall probe saw a deleted store on one kernel and not on another. Deleting a grouped
   fp8 GEMM's whole epilogue moved the probe by 0 +- 1 pp; on a bf16 Triton GEMM at the same 1400 W cap, deleting the
   C store read 6.6-22.7% faster with the clock 9% lower at K = 1024, so the saving was wall time, not clock. Price
   store changes with TCP_TCC_WRITE_REQ (the mechanism) plus paired timings and the real benchmark (the size)."

Neither kernel of the evidence is on this machine (Primus-Turbo's grouped fp8 GEMM; a Triton 8192^2 GEMM). The
relation "deleting the C store of a bf16 GEMM makes it faster, more so at short K" is measured on a FlyDSL bf16 GEMM
that is here (p3A of /shared/ab_kernels, N 3072, its k = 1024 tile table also used at k = 4096), on kbcheck's
cold-cache graph ruler (kernel time, not a wall probe at the power cap): p3a_store is the kernel as written,
p3a_nostore the same source with every C store sent to an offset past the buffer (dropped by the buffer range
check: no C byte written, the epilogue math, LDS staging and store instructions kept). The nostore arm's output is
wrong by design and is not checked; the store arm is checked against the baseline.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
META = {"order": "gemm__epilogue__01_1_the_facts_that_set_the_price", "page": "gemm/epilogue.md", "statements": [56]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MIN_SNR_DB = 40.0  # bf16 output rounded once from fp32: a correct kernel reads > 45 dB against the baseline

STORE = "C stored (p3A as written)"
DROP = "C store dropped (out-of-range offset)"


def run():
    store = kb.load_dir(os.path.join(HERE, "p3a_store"))
    drop = kb.load_dir(os.path.join(HERE, "p3a_nostore"))
    points = []
    for k in (1024, 4096):
        task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": k},
                                      workloads=[{"m": 512}, {"m": 4096}, {"m": 16384}]))
        for case in task.cases:
            m = int(case.split("=")[1])
            acc = kb.accuracy(task, store.run, case)
            snr = min(v["snr_db"] for v in acc.values())
            assert snr > MIN_SNR_DB, (k, case, acc)
            arms = {STORE: store.run, DROP: drop.run}
            control = k == 1024 and m == 4096
            if control:
                arms[STORE + ", copy"] = store.run
            times = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": 3072, "k": k, "m": m, "c_mib": m * 3072 * 2 >> 20}
            points.append(kb.point(place, times[DROP], times[STORE], labels=(DROP, STORE), claim="a", line=56,
                                   store_snr_db=snr))
            if control:
                points.append(kb.point(place, times[STORE], times[STORE + ", copy"],
                                       labels=(STORE, STORE + ", copy"), control=True, line=56))
    return {"points": points, "finding": "share of a bf16 GEMM's kernel time the C store takes, by K and m"}

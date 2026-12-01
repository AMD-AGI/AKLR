"""gemm/small_m.md §1 "Measure it the way the model step runs it", lines 63 (E3), 82 (E10) and 99 (E19):

63: "Rotate enough distinct copies of B to exceed the MALL, with an explicit count. aiter's run_perftest with the
automatic rotation count picked 201 copies and read 41.56 µs for a kernel that read 15.9-16.1 µs at every explicit
count from 8 to 128."
82: "Price aiter's rows through the deployed entry (aiter.tuned_gemm.gemm_a16w16), not a direct kernel call [...] A
row that a direct call measured 0.76 µs faster was 0.34 µs slower through the entry [...]"
99: "A memory-side headroom estimate needs a measured streaming ceiling, e.g. a plain read of the same B buffer, not
the datasheet bandwidth. 5.8 TB/s for a torch row sum over a 476 MB weight."

63 is about aiter's own ruler (run_perftest: torch profiler over num_iters eager calls rotating num copies of the
arguments); it is run here as aiter runs it, inside kb.card() and kb.quiet() so nothing else is on the card, with
num_iters 201 (E3's count) and the rotation count automatic (0) or explicit. 82 and 99 are on kbcheck's ruler.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb

META = {"order": "gemm__small_m__01_1_measure_it_the_way_the_model_step_runs", "page": "gemm/small_m.md",
        "statements": [63, 82, 99]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def perftest(fn, a, b, rotate, iters=201):
    from aiter.test_common import run_perftest

    with kb.card(), kb.quiet(timeout=60):
        _, us = run_perftest(fn, a, b, num_iters=iters, num_rotate_args=rotate)
    return us


def run():
    import torch
    import aiter.tuned_gemm as tg

    points, notes = [], []

    # --- 99: a streaming ceiling (torch row sum over B) against the datasheet, and against GEMMs on the same B size
    task = kb.Task(kb.schema_text(GEMM, axes={"n": 6144, "k": 30720}, workloads=[{"m": 8}]))
    for rows, cols, label in ((38720, 6144, "476 MB (E19)"), (6144, 30720, "360 MiB"), (6144, 16384, "192 MiB"),
                              (896, 7168, "12.25 MiB")):
        weight = torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")
        t = kb.time_arms(task, {"torch row sum": lambda w=weight: w.sum(dim=1),
                                "torch row sum (copy)": lambda w=weight: w.sum(dim=1)})
        gbs = [weight.numel() * 2 / us / 1e3 for us in t["torch row sum"]]
        place = {"op": "streaming read", "B_bytes": weight.numel() * 2, "B": label}
        points.append(kb.value(place, gbs, what="torch row sum, GB/s", unit="GB/s",
                               claimed=5798.0 if rows == 38720 else None, original=rows == 38720, line=99))
        if rows == 38720:
            points.append(kb.point(place, t["torch row sum"], t["torch row sum (copy)"],
                                   labels=("torch row sum", "torch row sum (copy)"), control=True, line=99))
        del weight
    # GEMMs streaming the same B against the row sum of that B: is the row sum a ceiling for them?
    for n, k, m, path in ((6144, 30720, 8, "gemm_n6144_k30720/808f4bdd568c6219.json"),
                          (6144, 16384, 8, "gemm_n6144_k16384/bcdd859c59f09017.json")):
        task_g = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task_g.cases[0]
        kern = kb.load_impl(IMPLS + path)
        acc = kb.accuracy(task_g, kern.run, case)["out"]
        notes.append(f"n{n} k{k} m{m} delivered snr {acc['snr_db']:.1f} dB")
        call, api = task_g.kernel_call(case), task_g.api_call(case)
        b = call["b"]
        t = kb.time_arms(task_g, {"torch row sum of B": lambda: b.sum(dim=1),
                                  "delivered FlyDSL GEMM": lambda: kern.run(**call),
                                  "aiter gemm_a16w16": lambda: task_g.contract.baseline.baseline(**api)})
        place = {"op": "gemm", "n": n, "k": k, "m": m, "B_MiB": n * k * 2 / 2**20}
        for arm in ("delivered FlyDSL GEMM", "aiter gemm_a16w16"):
            points.append(kb.point(place, t["torch row sum of B"], t[arm], labels=("torch row sum of B", arm),
                                   claim="a", line=99))
            points.append(kb.value(place, [n * k * 2 / us / 1e3 for us in t[arm]], what=f"{arm}, B GB/s",
                                   unit="GB/s", line=99))

    # --- 82: the deployed entry against a direct call of the same tuned FlyDSL row (aiter's flydsl_gemm)
    for m, n, k in ((96, 256, 6144), (8, 256, 6144), (4, 32, 6144), (2048, 160, 6144)):
        task_e = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task_e.cases[0]
        api = task_e.api_call(case)
        a, b = api["a"], api["b"]
        config = tg.get_GEMM_A16W16_config(M=m, N=n, K=k, bias=False, dtype=str(a.dtype), otype=str(a.dtype),
                                           scaleAB=False, bpreshuffle=False)
        if config["libtype"] != "flydsl":
            notes.append(f"entry at ({m},{n},{k}) is {config['libtype']}, not a FlyDSL row: skipped")
            continue
        name = config["kernelName"]
        direct = lambda: tg.flydsl_gemm(a, b, 0, config={"kernelName": name})
        ref = tg.gemm_a16w16(a, b)
        diff = float((direct().float() - ref.float()).abs().max())
        notes.append(f"({m},{n},{k}) {name}: direct vs entry max abs diff {diff}")
        t = kb.time_arms(task_e, {"direct flydsl_gemm call": direct,
                                  "deployed entry gemm_a16w16": lambda: tg.gemm_a16w16(a, b),
                                  "deployed entry gemm_a16w16 (copy)": lambda: tg.gemm_a16w16(a, b)})
        place = {"op": "gemm", "n": n, "k": k, "m": m, "row": name}
        points.append(kb.point(place, t["deployed entry gemm_a16w16"], t["direct flydsl_gemm call"],
                               labels=("deployed entry gemm_a16w16", "direct flydsl_gemm call"), claim=None,
                               original=(m == 96), line=82))
        if m == 96:
            points.append(kb.point(place, t["deployed entry gemm_a16w16"], t["deployed entry gemm_a16w16 (copy)"],
                                   labels=("deployed entry gemm_a16w16", "deployed entry gemm_a16w16 (copy)"),
                                   control=True, line=82))

    # --- 63: run_perftest, automatic rotation count against explicit ones, 201 iterations (E3); B of 48 MiB
    for m, n, k in ((8, 3072, 8192), (8, 1024, 2048)):
        a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        b = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
        fn = tg.gemm_a16w16
        place = {"op": "gemm", "n": n, "k": k, "m": m, "B_MiB": n * k * 2 / 2**20,
                 "ruler": "aiter run_perftest (torch profiler, eager, 201 iterations)"}
        try:
            auto = [perftest(fn, a, b, 0) for _ in range(3)]
        except Exception as error:  # noqa: BLE001 - the torch profiler beside AKLR's tracer
            notes.append(f"run_perftest failed: {type(error).__name__}: {error}")
            break
        points.append(kb.value(place, auto, what="run_perftest, automatic rotation count (201 copies)",
                               claimed=41.56 if n == 3072 else None, original=n == 3072, line=63))
        for rotate in (8, 32, 128):
            readings = [perftest(fn, a, b, rotate) for _ in range(3)]
            points.append(kb.value(place, readings, what=f"run_perftest, explicit rotation count {rotate}",
                                   claimed=16.0 if n == 3072 else None, original=n == 3072, line=63))
        torch.cuda.empty_cache()
    return {"points": points, "notes": notes,
            "finding": "row-sum streaming ceiling vs GEMMs on the same B; deployed entry vs direct call of the same "
                       "tuned row; run_perftest's automatic rotation count against explicit counts"}

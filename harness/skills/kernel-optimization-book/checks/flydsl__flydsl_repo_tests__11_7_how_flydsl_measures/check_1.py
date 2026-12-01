"""flydsl/flydsl_repo_tests.md, section 7 "How FlyDSL measures", line 216 (no evidence cited):
"With `num_rotate_args=0` it deep-copies every tensor argument, outputs included, and cycles through the copies: as
many as fit in min(8192 x L2 size, 90% of free memory), capped at `num_iters`. For GEMM-sized inputs that is one copy
per iteration, so the default reads cold-cache time and allocates up to `num_iters` copies of every argument."

FlyDSL's tests/test_common.py is not on this machine; the page says it is copied from aiter, and aiter's
`aiter.test_common.run_perftest` (installed) is the function measured here. The check runs it on the gemm op's
baseline (aiter's bf16 GEMM, AKLR timing inputs) with FlyDSL's defaults num_iters=20, num_warmup=3, and compares:
  - run_perftest default rotation (num_rotate_args=0)    vs  run_perftest with num_rotate_args=1 (no copies: warm)
  - run_perftest default rotation                         vs  AKLR's cold ruler (graph, cache flushed per call)
Each run_perftest call is taken with the card held and the pad quiet (kb.card + one kb.quiet block per call),
16 calls per arm alternating; the AKLR readings come from kb.time_arms (16 rounds), so that pair is not
round-paired. Axes: bytes of one argument set against the 4 MiB L2, and num_iters x that against the 256 MiB MALL.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__flydsl_repo_tests__11_7_how_flydsl_measures", "page": "flydsl/flydsl_repo_tests.md",
        "statements": [216]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (n, k, m, num_iters)
PLACES = [(1024, 1024, 1, 20), (1024, 7168, 1, 20), (4096, 7168, 1, 20), (1024, 1024, 1, 100), (8192, 8192, 4096, 20)]
ROUNDS = 16


def _perftest(fn, kwargs, num_iters, rotate):
    import logging
    from aiter.test_common import run_perftest
    logging.getLogger("aiter").setLevel(logging.ERROR)
    with kb.quiet():
        _, us = run_perftest(fn, num_iters=num_iters, num_warmup=3, num_rotate_args=rotate, **kwargs)
    return float(us)




def run():
    import torch
    points, notes = [], []
    for n, k, m, iters in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        fn = task.contract.baseline.baseline
        with kb.card():
            call = task.api_call(case)
            arg_bytes = sum(v.numel() * v.element_size() for v in call.values() if torch.is_tensor(v))
            props = torch.cuda.get_device_properties(0)
            l2 = getattr(props, "L2_cache_size", 4096 * 1024)
            free = torch.cuda.mem_get_info(0)[0]
            copies = min(iters, int((min(l2 * 64 * 128, free * 0.9) + arg_bytes - 1) // arg_bytes))
            rot, warm = [], []
            for r in range(ROUNDS + 1):
                order = [(rot, 0), (warm, 1)] if r % 2 else [(warm, 1), (rot, 0)]
                for lst, rotate in order:
                    t = _perftest(fn, call, iters, rotate)
                    if r > 0:
                        lst.append(t)
            ctrl = [_perftest(fn, call, iters, 0) for _ in range(ROUNDS)]
        aklr = kb.time_kernels(task, case, {}, baseline=True, rounds=ROUNDS)["baseline"]
        rot, warm, ctrl = kb._at_case(rot, case), kb._at_case(warm, case), kb._at_case(ctrl, case)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "num_iters": iters, "arg_MiB": round(arg_bytes / 2**20, 2),
                 "rotated_MiB": round(copies * arg_bytes / 2**20, 1), "copies": copies, "L2_bytes_torch": l2}
        notes.append(f"n={n} k={k} m={m} iters={iters}: {copies} copies of {arg_bytes/2**20:.2f} MiB")
        points.append(kb.point(place, warm, rot, labels=("run_perftest num_rotate_args=1 (warm)",
                                                         "run_perftest default rotation"),
                               claim="a", line=216, original=False))
        points.append(kb.point(place, rot, aklr, labels=("run_perftest default rotation",
                                                         "AKLR graph ruler, cache flushed per call"),
                               claim="tie", line=216, original=False))
        if (n, k, m, iters) == PLACES[1]:
            points.append(kb.point(place, rot, ctrl, labels=("run_perftest default rotation",
                                                             "run_perftest default rotation (again)"),
                                   control=True, line=216))
    # The MALL boundary on one ruler: 8 MiB of arguments, rotated over 20 copies (160 MiB, fits the 256 MiB MALL)
    # against the same call rotated over 100 copies (800 MiB, does not); run_perftest caps the copies at num_iters.
    n, k, m = 1024, 4096, 1
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    case = task.cases[0]
    fn = task.contract.baseline.baseline
    with kb.card():
        call = task.api_call(case)
        r20, r100, warm = [], [], []
        for r in range(ROUNDS + 1):
            order = [(r20, 20, 0), (r100, 100, 0), (warm, 20, 1)]
            if r % 2:
                order.reverse()
            for lst, iters, rotate in order:
                t = _perftest(fn, call, iters, rotate)
                if r > 0:
                    lst.append(t)
    r20, r100, warm = (kb._at_case(x, case) for x in (r20, r100, warm))
    place = {"op": "gemm", "n": n, "k": k, "m": m, "arg_MiB": 8.0, "compare": "rotated 160 MiB vs 800 MiB"}
    points.append(kb.point(place, r20, r100, labels=("run_perftest default, num_iters=20 (20 copies, 160 MiB)",
                                                     "run_perftest default, num_iters=100 (100 copies, 800 MiB)"),
                           claim="tie", line=216, original=False))
    points.append(kb.point(place, warm, r20, labels=("run_perftest num_rotate_args=1 (warm)",
                                                     "run_perftest default, num_iters=20 (20 copies, 160 MiB)"),
                           claim="a", line=216, original=False))
    return {"points": points, "finding": "; ".join(notes)}

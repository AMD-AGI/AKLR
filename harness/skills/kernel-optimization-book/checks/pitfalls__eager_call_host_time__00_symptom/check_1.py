"""pitfalls/eager_call_host_time.md, Symptom, line 17 (E1, E2):

"A kernel recorded well above its baseline makes a step slower where it is called eagerly. A Kimi-K3 biased
top-16-of-896 router kernel was recorded at 2.98-8.53x over aiter's `biased_grouped_topk` (E2). In graph replays it
was 2.84x faster at 2732 tokens and 7.10x at 16384; called eagerly back to back it took 85.8 and 96.1 us per call
against aiter's 15.5 and 65.5, 0.18x and 0.68x (E1)."

The router kernel is the delivered ac401aa1545b29d7 (n_tokens 893..16384). Two rulers:
- graph: kbcheck's ruler (CUDA-graph replay, cache flushed before each call), kernel vs aiter's baseline;
- eager: built here, because the statement is about it. Per round (one kb.quiet() block, card held), each arm in a
  shuffled order: synchronize, 50 eager calls back to back on the same tensors with nothing queued, synchronize;
  the reading is the host wall time / 50 (time.perf_counter). That is E1's "eager calls back to back" row, read as
  wall time per call rather than CUDA events (with nothing queued both are host-paced). The kernel is called the
  way AKLR serves it (kb.load_impl: AKLR's FlyDSL launch cache, since FlyDSL here is 0.5, not 0.3.2).
Places: n_tokens 8 and 64 (served by the other delivered kernel's range, read with this one), 893, 2732, 9397, 16384.
"""
import random
import sys
import time

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__eager_call_host_time__00_symptom", "page": "pitfalls/eager_call_host_time.md",
        "statements": [17]}

ROUTER = ("/exp/aklr/aklr/plugins/aiter/provider/topk/impls/flydsl/"
          "biased_grouped_topk_renormalize_n_experts896_topk16/ac401aa1545b29d7.json")
SIZES = [64, 893, 2732, 9397, 16384]
CALLS = 50
ROUNDS = 16


def eager_rounds(task, arms, case, rounds=ROUNDS, calls=CALLS, seed=0):
    import torch
    names = list(arms)
    out = {n: [] for n in names}
    with kb.card():
        for n in names:
            for _ in range(5):
                arms[n]()
        torch.cuda.synchronize()
        for index in range(-1, rounds):
            with kb.quiet():
                for n in random.Random(f"eager{seed}:{index}").sample(names, k=len(names)):
                    fn = arms[n]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(calls):
                        fn()
                    torch.cuda.synchronize()
                    if index >= 0:
                        out[n].append((time.perf_counter() - t0) / calls * 1e6)
    return {n: kb._at_case(v, case) for n, v in out.items()}


def ref_mismatch(task, router, case):
    """Fraction of (token, slot) ids that differ from a float64 reference (sigmoid(logit)+bias, top 16, lower
    expert first on a tie), for the router kernel and for aiter, on the same inputs."""
    import torch
    with kb.card():
        acall = task.api_call(case)
        kcall = {k: acall[k] for k in task.schema.kernel_call_keys if k in acall}
        n = acall["router_logits"].shape[0]
        kcall["topk_weights"] = torch.empty(n, 16, dtype=torch.float32, device="cuda")
        kcall["topk_ids"] = torch.empty(n, 16, dtype=torch.int32, device="cuda")
        router.run(**kcall)
        task.contract.baseline.baseline(**acall)
        torch.cuda.synchronize()
        key = torch.sigmoid(acall["router_logits"].double()) + acall["correction_bias"].double()
        e = key.shape[1]
        # stable descending order: ties go to the lower expert
        order = torch.sort(key, dim=1,
                           descending=True, stable=True).indices[:, :16].int()
        out = {}
        for name, ids in (("router", kcall["topk_ids"]), ("aiter", acall["topk_ids"])):
            out[name] = {"ordered": float((ids != order).float().mean()),
                         "as_sets": float((ids.sort(dim=1).values != order.sort(dim=1).values).float().mean())}
        return out


def queued_rounds(task, arms, case, rounds=ROUNDS, calls=20, seed=1):
    """Eager calls behind queued GPU work, as in a model step: each of ``calls`` iterations enqueues a bf16
    4096^3 matmul (about 100 us of GPU time) and then the arm's call; the reading is host wall time per iteration."""
    import torch
    x = torch.randn(4096, 4096, dtype=torch.bfloat16, device="cuda")
    y = torch.empty_like(x)
    names = list(arms)
    out = {n: [] for n in names}
    with kb.card():
        for n in names:
            for _ in range(3):
                torch.mm(x, x, out=y); arms[n]()
        torch.cuda.synchronize()
        for index in range(-1, rounds):
            with kb.quiet():
                for n in random.Random(f"queued{seed}:{index}").sample(names, k=len(names)):
                    fn = arms[n]
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(calls):
                        torch.mm(x, x, out=y)
                        fn()
                    torch.cuda.synchronize()
                    if index >= 0:
                        out[n].append((time.perf_counter() - t0) / calls * 1e6)
    return {n: kb._at_case(v, case) for n, v in out.items()}


def run():
    points = []
    notes = []
    task = kb.Task(kb.schema_text(ROUTER, workloads=[{"n_tokens": s} for s in SIZES]))
    router = kb.load_impl(ROUTER)
    baseline = task.contract.baseline.baseline
    for case in task.cases:
        n = int(kb._case_axes(case)["n_tokens"])
        acc = kb.accuracy(task, router.run, case)
        notes.append(f"{case}: vs aiter snr_db weights {acc['topk_weights']['snr_db']:.1f} ids "
                     f"{acc['topk_ids']['snr_db']:.1f}; ids off a float64 reference {ref_mismatch(task, router, case)}")
        place = {"op": "biased_grouped_topk", "n_experts": 896, "topk": 16, "n_tokens": n}
        g = kb.time_kernels(task, case, {"router": router.run}, baseline=True)
        points.append(kb.point(dict(place, ruler="graph replay, flushed"), g["router"], g["baseline"],
                               labels=("FlyDSL router kernel", "aiter biased_grouped_topk"), claim="a",
                               original=n in (893, 2732, 9397, 16384), line=17))
        kcall, acall = task.kernel_call(case), task.api_call(case)
        arms = {"router": lambda: router.run(**kcall), "aiter": lambda: baseline(**acall)}
        if n == 2732:
            arms["router_again"] = arms["router"]
        e = eager_rounds(task, arms, case)
        points.append(kb.point(dict(place, ruler="eager back to back, host wall / call"), e["router"], e["aiter"],
                               labels=("FlyDSL router kernel, eager", "aiter biased_grouped_topk, eager"),
                               claim="b", original=n in (2732, 16384), line=17))
        points.append(kb.value(dict(place, ruler="eager back to back, host wall / call", arm="router"), e["router"],
                               what="router kernel us per eager call",
                               claimed={2732: 85.79, 16384: 96.13}.get(n), original=n in (2732, 16384), line=17))
        points.append(kb.value(dict(place, ruler="eager back to back, host wall / call", arm="aiter"), e["aiter"],
                               what="aiter us per eager call", claimed={2732: 15.49, 16384: 65.48}.get(n), original=n in (2732, 16384), line=17))
        if n in (2732, 16384):
            q = queued_rounds(task, {"router": arms["router"], "aiter": arms["aiter"],
                                     "matmul only": lambda: None}, case)
            qplace = dict(place, ruler="eager behind a 4096^3 bf16 matmul per call, host wall / iteration")
            points.append(kb.point(qplace, q["router"], q["aiter"],
                                   labels=("matmul + FlyDSL router kernel, eager", "matmul + aiter, eager"),
                                   claim=None, line=17))
            points.append(kb.value(dict(qplace, arm="matmul only"), q["matmul only"], what="matmul alone us / iteration",
                                   line=17))
        if n == 2732:
            points.append(kb.point(dict(place, ruler="eager back to back, host wall / call"), e["router"],
                                   e["router_again"], labels=("router eager", "router eager again"),
                                   control=True, line=17))
    return {"points": points, "finding": "; ".join(notes)}

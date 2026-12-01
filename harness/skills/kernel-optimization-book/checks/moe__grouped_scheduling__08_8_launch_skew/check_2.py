"""Boundary places for check_1.py (same arms, same statement).

moe/grouped_scheduling.md, section 8 "Launch skew", line 277 (evidence E40):

"Turbo's MXFP4 NT makes workgroup `bid < 128` run `bid` iterations of `s_sleep 2` ... before starting ...
Against a ramp over all 256 ranks ... no delay at all took 0.84% less time against the same ramp: over no skew,
the 128-rank ramp is level on the total ... Measure a launch skew against no delay, not against another ramp.
(field, E40) On a dense persistent grid, delaying half of each XCD's workgroups paid 1-3% at 6-20 tiles per
workgroup and nothing at ~60."

E40: bf16 dense GEMM N=3072 K=512, start delay on half of each XCD's workgroups: m=35107 +2.92%, m=104093 +1.06%,
m=342073 +0.02% (about 6.5 / 19 / 63 tiles per workgroup).

Arms, all built from the delivered persistent GEMM gemm_n3072_k512/fa4e12923a15c59a (one line changed each):
  nodelay   _STAGGER = 0: every workgroup starts at once
  half_xcd  odd workgroups of each XCD (pid // 8 odd) run 3 x s_sleep 32 before the first fill, at every m
            (the delivered kernel does this at m <= 200000 only)
  ramp128   workgroup pid < 128 runs pid x s_sleep 2 before the first fill (Turbo's ramp, on this GEMM)
Axis: tiles per workgroup (m; N and K are fixed by the kernel). Places from 1 tile per workgroup (m=4096) to ~63.
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_scheduling__08_8_launch_skew", "page": "moe/grouped_scheduling.md",
        "statements": [277]}

HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3072_k512/fa4e12923a15c59a.json"
MS = [8192, 12288, 65536]
ORIGINAL = {35107, 104093, 342073}


def tiles_per_wg(m):
    tiles = -(-m // 256) * (3072 // 256)
    g = max(8, min(256, tiles) // 8 * 8)
    return round(tiles / g, 1)


def run():
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in MS]))
    arms = {name: kb.load_dir(os.path.join(HERE, name)) for name in ("nodelay", "half_xcd", "ramp128")}
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        for name, k in arms.items():
            a = kb.accuracy(task, k.run, case)
            acc[f"{case} {name}"] = a
            print(case, name, a, flush=True)
        runs = {name: k.run for name, k in arms.items()}
        if m == 8192:
            runs["nodelay_again"] = arms["nodelay"].run
        t = kb.time_kernels(task, case, runs)
        place = {"op": "gemm", "n": 3072, "k": 512, "m": m, "tiles_per_wg": tiles_per_wg(m)}
        # the statement: half-XCD delay pays at 6-20 tiles per workgroup, nothing at ~60
        tp = tiles_per_wg(m)
        claim = "a" if 6 <= tp <= 20 else ("tie" if tp >= 50 else None)
        points.append(kb.point(place, t["half_xcd"], t["nodelay"],
                               labels=("half of each XCD sleeps 3x s_sleep 32", "no start delay"),
                               claim=claim, original=m in ORIGINAL, line=277))
        # Turbo's 128-rank ramp against no delay: the page says level on the total
        points.append(kb.point(dict(place, arm="ramp"), t["ramp128"], t["nodelay"],
                               labels=("ramp: pid<128 sleeps pid x s_sleep 2", "no start delay"),
                               claim="tie", original=False, line=277))
        if m == 8192:
            points.append(kb.point(dict(place, arm="control"), t["nodelay"], t["nodelay_again"],
                                   labels=("no start delay", "no start delay (again)"), control=True, line=277))
    return {"points": points, "accuracy": acc,
            "finding": "half-XCD start delay and 128-rank ramp against no delay on the delivered N3072 K512 "
                       "persistent bf16 GEMM, 1 to 63 tiles per workgroup"}

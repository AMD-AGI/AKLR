"""gemm/measurement.md § 7 "The operating point and the denominator".

line 186: "Each arm at its own best configuration. A configuration pinned for both arms can be one kernel's best
and the other's worst."  (unmarked)
line 188: "Re-measure the competitor column yourself ... (field, E25) the competitor reached only 0.966-0.990 of
its own frozen column"  -- the frozen column and gemm_a4w4 training shapes are not here; this check reads the
competitor (aiter's bf16 GEMM, AKLR's baseline) at every place in every run, so its run-to-run spread on this
ruler is on record.
lines 194/196: measured ceilings vs the datasheet's 8 TB/s HBM: read-only, write-only and copy streams of 2 GiB.

Arms for 186: the delivered FlyDSL split-K-waves GEMM builder (gemm_n1024_k7168/339a1e8f35d37e20, _build_skw),
copied to ./skw with its config settable. Structure arm = W waves splitting K (2 vs 4); configuration = TN, the
output tile width (4, 8, 16). At each place the two structures are compared once each at its own best TN and
once with TN pinned to a value that is (or was, at another shape) somebody's choice.
"""
import os, sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__measurement__07_7_the_operating_point_and_the_denominato", "page": "gemm/measurement.md",
        "statements": [186, 188, 194, 196]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (m, n, k, best TN (same for W=2 and W=4 in exploration), pinned TN)
PLACES = [
    (32, 1024, 7168, 8, 16),   # the delivered kernel's shape; pinned at a worse TN
    (32, 4096, 7168, 16, 8),   # TN 8 pinned from the n=1024 tuning
    (128, 1024, 7168, 16, 4),  # pinned at the worst TN
    (8, 1024, 7168, 4, 16),
    (32, 4096, 2048, 16, 4),
]


def cfg(W, TN, m, k):
    TM = 32 if m >= 128 else 16
    LB = TM * 128 + max(1, TN // 8) * 1024
    R = min(6, 160 * 1024 // (W * LB), k // W // 64)
    return (W, TN, R, TM, None, 1)


def arm(W, TN, m, k):
    mod = kb.load_dir(os.path.join(HERE, "skw"))
    mod.CFG = cfg(W, TN, m, k)
    return mod.run


def run():
    import torch
    points = []
    for m, n, k, best, pinned in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        assert case == f"m={m}"
        arms = {}
        for W in (2, 4):
            for TN in sorted({best, pinned}):
                label = f"skw {W} K-split waves, tile N {TN}"
                arms[label] = arm(W, TN, m, k)
                acc = kb.accuracy(task, arms[label], case)["out"]
                assert acc["snr_db"] > 40, (label, case, acc)   # the delivered kernel reads 47 dB at m=32 n=1024
        ctl = f"skw 4 K-split waves, tile N {best} (again)"
        arms[ctl] = arm(4, best, m, k)
        t = kb.time_kernels(task, case, arms, baseline=True)
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        orig = (m, n, k) == (32, 1024, 7168)
        L = lambda W, TN: f"skw {W} K-split waves, tile N {TN}"
        points.append(kb.point({**place, "config": f"each at own best tile N {best}"}, t[L(2, best)], t[L(4, best)],
                               labels=(L(2, best), L(4, best)), line=186, original=orig))
        points.append(kb.point({**place, "config": f"pinned tile N {pinned}"}, t[L(2, pinned)], t[L(4, pinned)],
                               labels=(L(2, pinned), L(4, pinned)), line=186, original=orig))
        points.append(kb.point(place, t[L(4, best)], t[ctl], labels=(L(4, best), ctl), control=True, line=186))
        points.append(kb.value(place, t["baseline"], what="aiter bf16 gemm (baseline) time", line=188))
    # measured streaming ceilings (lines 194/196)
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 32}]))
    nbytes = 2 << 30
    x = torch.empty(nbytes // 2, dtype=torch.bfloat16, device="cuda").normal_()
    y = torch.empty_like(x)
    acc = torch.empty((), dtype=torch.float32, device="cuda")
    t = kb.time_arms(task, {"copy": lambda: y.copy_(x), "fill": lambda: y.fill_(1.0),
                            "read (sum)": lambda: torch.sum(x, dim=0, dtype=torch.float32, out=acc)}, rounds=8)
    for label, moved in (("copy", 2 * nbytes), ("fill", nbytes), ("read (sum)", nbytes)):
        tbs = [moved / (us * 1e-6) / 1e12 for us in t[label]]
        points.append(kb.value({"op": "hbm_stream", "pattern": label, "bytes": nbytes}, tbs,
                               what=f"{label} TB/s (bytes moved / time)", claimed=8.0, unit="TB/s", line=194))
    return {"points": points, "finding": "the winner between 2 and 4 K-split waves changes with the pinned tile "
            "width at some places; streams reach a fraction of 8 TB/s"}

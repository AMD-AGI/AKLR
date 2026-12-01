"""gemm/workflow.md, section "The round discipline" (no evidence cited; Primus-Turbo's loop rules).

line 115: "One change per measured round. ... A new MFMA atom plus a new LDS stage is two, and their effects
           cannot be separated afterwards."
line 124: "Full: every scored shape. Run it when a quick gain is under about 5%, ... after any control-flow or
           layout change."
line 126: "Never drop a shape inside a level."
line 127: "Accept mechanically. ... rolls back any round where a core shape regresses by 5% or more ..."

What a timing can decide here: (a) whether one change to a tuned kernel moves different shapes in different
directions (if it never did, a subset would suffice: lines 124/126/127), and (b) whether two changes interact, so
that the gain of the pair says nothing about each one (line 115).

Kernel: the delivered FlyDSL bf16 GEMM gemm_n1024_k7168 (339a1e8f35d37e20), its split-K-in-workgroup builder
`_build_skw(m, n, k, W, TN, R, TM, TME, ROT)`, at its tuned config per m (`_SKW_CONFIG`) and, off its table, at
n 4096 k 2048 with the tile-grid winners of the sibling check gemm__autotune__03 (B 16 MiB > 4 MiB L2,
1024-2048 tiles vs 256 CUs, against n 1024 k 7168: B 14 MiB, 64-128 tiles, 112 K steps).
Two one-knob changes of the incumbent, each applied at every place, and both together (a 2x2 at each place):
  - "W2": 2 waves split K inside the workgroup instead of 4 (split-K depth, a loop-design change);
  - "R2": a 2-slot LDS ring instead of the tuned 4-6 (staging depth).
"""
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "gemm__workflow__05_the_round_discipline", "page": "gemm/workflow.md",
        "statements": [115, 124, 126, 127]}

IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = {(1024, 7168): None,                       # incumbents from the delivered _SKW_CONFIG
          (4096, 2048): {16: (4, 16, 4, 16, None, 1), 128: (4, 16, 4, 32, None, 1)}}
MS = {(1024, 7168): [16, 64, 128], (4096, 2048): [16, 128]}


def _maker(mod, m, n, k, cfg):
    launch = mod.flyc.compile[mod._COMPILE_HINTS](mod._build_skw(m, n, k, *cfg))

    def run(*, a, b, trans_b, bias, out_dtype, out):
        launch(a, b, out, stream=mod.fx.Stream(torch.cuda.current_stream(a.device)))
    return run


def _with(cfg, W=None, R=None):
    c = list(cfg)
    if W is not None:
        c[0] = W
    if R is not None:
        c[2] = R
    return tuple(c)


def run():
    points, rows = [], []
    mod = kb.load_dir(kb.unpack_impl(IMPL))
    for (n, k), table in SHAPES.items():
        task = kb.Task(kb.schema_text(IMPL, axes={"n": n, "k": k}, workloads=[{"m": m} for m in MS[(n, k)]]))
        for case in task.cases:
            m = int(case.split("=")[1])
            inc = (mod._SKW_CONFIG if table is None else table)[m]
            cfgs = {"incumbent": inc, "W2": _with(inc, W=2), "R2": _with(inc, R=2), "W2 R2": _with(inc, W=2, R=2)}
            kernels = {}
            for label, cfg in cfgs.items():
                try:
                    kernels[label] = _maker(mod, m, n, k, cfg)
                except Exception as e:   # a config the builder rejects is no arm
                    print(case, label, cfg, "build failed:", repr(e)[:200])
            control = (n, k, m) == (1024, 7168, 64)
            if control:
                kernels["incumbent twin"] = _maker(mod, m, n, k, inc)
            snr = {}
            for label, fn in kernels.items():
                snr[label] = min(v.get("snr_db", -1e9) for v in kb.accuracy(task, fn, case).values())
                print(case, label, f"snr {snr[label]:.1f} dB")
            # bound: within 3 dB of the incumbent's own SNR against the baseline, and >= 30 dB
            for label in [lb for lb, v in snr.items() if v < max(30.0, snr["incumbent"] - 3.0)]:
                print(case, "rejected", label)
                kernels.pop(label)
            times = kb.time_kernels(task, case, kernels)
            base = {"op": "gemm", "n": n, "k": k, "m": m, "incumbent": str(inc)}
            if control:
                points.append(kb.point(dict(base, arm="control"), times["incumbent"], times["incumbent twin"],
                                       labels=("tuned split-K tile", "same, second label"), control=True,
                                       line=126))
            # lines 124/126/127: each one-knob change against the incumbent, at every shape
            for label, line, what in (("W2", 126, "split-K depth 2 waves (was 4)"),
                                      ("R2", 127, "LDS ring 2 slots (was %d)" % inc[2])):
                if label in times:
                    p = kb.point(dict(base, arm=label), times[label], times["incumbent"],
                                 labels=(f"one change: {what}", f"tuned (W,TN,R,TM,TME,ROT)={inc}"),
                                 line=line, original=False)
                    points.append(p)
                    rows.append(f"n{n} k{k} m{m} {label}: {p['gap_pct']:+.1f}% ({p['winner']})")
            # line 115: the pair, and each change measured on top of the other
            if "W2 R2" in times:
                p = kb.point(dict(base, arm="W2 R2"), times["W2 R2"], times["incumbent"],
                             labels=("two changes: W2 and R2", f"tuned {inc}"), line=115, original=False)
                points.append(p)
                rows.append(f"n{n} k{k} m{m} W2+R2: {p['gap_pct']:+.1f}% ({p['winner']})")
                if "R2" in times:
                    p = kb.point(dict(base, arm="W2 given R2"), times["W2 R2"], times["R2"],
                                 labels=("W2 on a 2-slot ring", "W4 on a 2-slot ring"), line=115, original=False)
                    points.append(p)
                    rows.append(f"n{n} k{k} m{m} W2|R2: {p['gap_pct']:+.1f}% ({p['winner']})")
                if "W2" in times:
                    p = kb.point(dict(base, arm="R2 given W2"), times["W2 R2"], times["W2"],
                                 labels=("2-slot ring at W2", f"{inc[2]}-slot ring at W2"), line=115,
                                 original=False)
                    points.append(p)
                    rows.append(f"n{n} k{k} m{m} R2|W2: {p['gap_pct']:+.1f}% ({p['winner']})")
    return {"points": points, "finding": "; ".join(rows)}

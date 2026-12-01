"""gemm/autotune.md line 133, section 3 "Staged searches" (no evidence cited):
"When a search stalls, change the family of the dimension you search (split-K, MFMA shape, cache modifier,
`waves_per_eu`, scale prefetch). Do not re-sweep the same tile grid."

Tested on the delivered FlyDSL bf16 GEMM gemm_n1024_k7168 (339a1e8f35d37e20), whose split-K-in-workgroup tile
builder `_build_skw(m, n, k, W, TN, R, TM, TME, ROT)` was tuned per m (`_SKW_CONFIG`). The incumbent is the stalled
search's result. At m 16, 64, 128 each arm moves one knob of the incumbent:
  - tile grid (the family the statement says not to re-sweep): TN (output columns per tile), TM (rows per tile);
  - other families: W (waves splitting K inside a workgroup: the split-K depth) and R (LDS ring slots: the
    prefetch depth).
Each point is (other arm, incumbent): a winner 'a' means that one-knob move beats the tuned config.
Statements 125 and 127 (Primus-Turbo's _autotune_mxfp8 / _autotune_mxfp4_config stage order) describe code that
is not on this machine; this check counts whether it is present (value points, line 125/127).
"""
import importlib.util
import os
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb
import torch

META = {"order": "gemm__autotune__03_3_staged_searches", "page": "gemm/autotune.md", "statements": [125, 127, 133]}

IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 1024, 7168

# per m: incumbent (from _SKW_CONFIG) and one-knob moves: (label, family, config)
ARMS = {
    16: [("TN4", "tile", (4, 4, 6, 16, 8, 1)), ("TN16", "tile", (4, 16, 6, 16, 8, 1)),
         ("TM16 full", "tile", (4, 8, 6, 16, None, 1)),
         ("W2", "splitk", (2, 8, 6, 16, 8, 1)), ("W8", "splitk", (8, 8, 6, 16, 8, 1)),
         ("R3", "ring", (4, 8, 3, 16, 8, 1)), ("R10", "ring", (4, 8, 10, 16, 8, 1))],
    64: [("TN8", "tile", (4, 8, 6, 16, None, 1)), ("TM32", "tile", (4, 16, 6, 32, None, 1)),
         ("W2", "splitk", (2, 16, 6, 16, None, 1)), ("W8 R4", "splitk", (8, 16, 4, 16, None, 1)),
         ("R3", "ring", (4, 16, 3, 16, None, 1)), ("R10", "ring", (4, 16, 10, 16, None, 1))],
    128: [("TN8", "tile", (4, 8, 4, 32, None, 27)), ("TM16", "tile", (4, 16, 4, 16, None, 27)),
          ("W2", "splitk", (2, 16, 4, 32, None, 27)), ("W8 R3", "splitk", (8, 16, 3, 32, None, 27)),
          ("R3", "ring", (4, 16, 3, 32, None, 27)), ("R6", "ring", (4, 16, 6, 32, None, 27))],
}


# Off the tuned table: n 4096, k 2048 (tiles 1024-2048 against 256 CUs, B 16 MiB > 4 MiB L2). The stage-1 winner
# is the best of the tile grid TN {4,8,16} x TM {16,32} at W4 R4 (found by a 6-round sweep beforehand: m 16
# (4,16,4,16) 4.89 us, m 128 (4,16,4,32) 14.66 us); the moves are taken from it.
STAGED = {
    16: ((4, 16, 4, 16, None, 1),
         [("TN8", "tile", (4, 8, 4, 16, None, 1)), ("TM32", "tile", (4, 16, 4, 32, None, 1)),
          ("W2", "splitk", (2, 16, 4, 16, None, 1)), ("W8 R2", "splitk", (8, 16, 2, 16, None, 1)),
          ("R8", "ring", (4, 16, 8, 16, None, 1)), ("R2", "ring", (4, 16, 2, 16, None, 1))]),
    128: ((4, 16, 4, 32, None, 1),
          [("TN8", "tile", (4, 8, 4, 32, None, 1)), ("TM16", "tile", (4, 16, 4, 16, None, 1)),
           ("W2", "splitk", (2, 16, 4, 32, None, 1)), ("W8 R2", "splitk", (8, 16, 2, 32, None, 1)),
           ("R2", "ring", (4, 16, 2, 32, None, 1)), ("R3", "ring", (4, 16, 3, 32, None, 1))]),
}
N2, K2 = 4096, 2048


def _maker(mod, m, cfg, n=N, k=K):
    launch = mod.flyc.compile[mod._COMPILE_HINTS](mod._build_skw(m, n, k, *cfg))

    def run(*, a, b, trans_b, bias, out_dtype, out):
        launch(a, b, out, stream=mod.fx.Stream(torch.cuda.current_stream(a.device)))
    return run


def _turbo_present():
    hits = 0
    for root in ("/opt", "/exp", "/usr/local/lib", "/root"):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules", ".flydsl")]
            for f in filenames:
                if f in ("gemm_mxfp8_kernel.py", "gemm_mxfp4_kernel.py"):
                    try:
                        src = open(os.path.join(dirpath, f), errors="ignore").read()
                    except OSError:
                        continue
                    hits += ("_autotune_mxfp8" in src) or ("_autotune_mxfp4_config" in src)
    return float(hits + (importlib.util.find_spec("primus_turbo") is not None))


def run():
    points = []
    turbo = _turbo_present()
    for line, what in ((125, "Primus-Turbo _autotune_mxfp8 source present (count)"),
                       (127, "Primus-Turbo _autotune_mxfp4_config source present (count)")):
        points.append(kb.value({"op": "gemm", "kernel": "primus_turbo staged autotune"}, [turbo], what=what,
                               unit="count", line=line, original=True))
    mod = kb.load_dir(kb.unpack_impl(IMPL))       # the delivered source, its builder reachable
    served = kb.load_impl(IMPL).run              # the incumbent as AKLR serves it
    task = kb.Task(kb.schema_text(IMPL, axes={"n": N, "k": K}, workloads=[{"m": m} for m in ARMS]))
    rows = []
    for case in task.cases:
        m = int(case.split("=")[1])
        inc_cfg = mod._SKW_CONFIG[m]
        kernels = {"incumbent": _maker(mod, m, inc_cfg), "incumbent twin": _maker(mod, m, inc_cfg),
                   "served": served}
        family = {}
        for label, fam, cfg in ARMS[m]:
            kernels[label] = _maker(mod, m, cfg)
            family[label] = fam
        # bound: within 3 dB of the incumbent's SNR against the baseline, and >= 30 dB
        snr = {}
        for label, fn in list(kernels.items()):
            acc = kb.accuracy(task, fn, case)
            snr[label] = min(v.get("snr_db", -1e9) for v in acc.values())
            print(case, label, f"snr {snr[label]:.1f} dB")
        bad = [lb for lb, s in snr.items() if s < max(30.0, snr["incumbent"] - 3.0)]
        print(case, "rejected", bad)
        for label in bad:
            kernels.pop(label)
        times = kb.time_kernels(task, case, kernels)
        base = {"op": "gemm", "n": N, "k": K, "m": m, "incumbent": str(inc_cfg)}
        points.append(kb.point(dict(base, arm="control"), times["incumbent"], times["incumbent twin"],
                               labels=("tuned split-K tile (incumbent)", "same, second label"), control=True,
                               line=133))
        if "served" in times:
            points.append(kb.point(dict(base, arm="served"), times["incumbent"], times["served"],
                                   labels=("tuned config, rebuilt by this check", "tuned config, served by AKLR"),
                                   line=133))
        for label, fam, cfg in ARMS[m]:
            if label not in times:
                continue
            p = kb.point(dict(base, arm=label, family=fam),
                         times[label], times["incumbent"],
                         labels=(f"{fam} move {label} {cfg}", f"tuned (W,TN,R,TM,TME,ROT)={inc_cfg}"),
                         line=133, original=False)
            points.append(p)
            rows.append(f"m={m} {fam}:{label} gap {p['gap_pct']:+.1f}% winner {p['winner']}")
    task2 = kb.Task(kb.schema_text(IMPL, axes={"n": N2, "k": K2}, workloads=[{"m": m} for m in STAGED]))
    for case in task2.cases:
        m = int(case.split("=")[1])
        inc_cfg, moves = STAGED[m]
        kernels = {"stage1": _maker(mod, m, inc_cfg, N2, K2)}
        for label, fam, cfg in moves:
            kernels[label] = _maker(mod, m, cfg, N2, K2)
        snr = {}
        for label, fn in kernels.items():
            snr[label] = min(v.get("snr_db", -1e9) for v in kb.accuracy(task2, fn, case).values())
            print(case, label, f"snr {snr[label]:.1f} dB")
        for label in [lb for lb, v in snr.items() if v < max(30.0, snr["stage1"] - 3.0)]:
            kernels.pop(label)
        times = kb.time_kernels(task2, case, kernels, baseline=True)
        base = {"op": "gemm", "n": N2, "k": K2, "m": m, "incumbent": str(inc_cfg)}
        for label, fam, cfg in moves:
            if label not in times:
                continue
            p = kb.point(dict(base, arm=label, family=fam), times[label], times["stage1"],
                         labels=(f"{fam} move {label} {cfg}", f"tile-grid winner (W,TN,R,TM,TME,ROT)={inc_cfg}"),
                         line=133)
            points.append(p)
            rows.append(f"n=4096 k=2048 m={m} {fam}:{label} gap {p['gap_pct']:+.1f}% winner {p['winner']}")
        p = kb.point(dict(base, arm="baseline"), times["stage1"], times["baseline"],
                     labels=(f"split-K tile builder, tile-grid winner {inc_cfg}", "aiter baseline (torch/hipBLASLt)"),
                     line=133)
        points.append(p)
        rows.append(f"n=4096 k=2048 m={m} builder/baseline gap {p['gap_pct']:+.1f}% winner {p['winner']}")
    return {"points": points, "finding": "; ".join(rows)}

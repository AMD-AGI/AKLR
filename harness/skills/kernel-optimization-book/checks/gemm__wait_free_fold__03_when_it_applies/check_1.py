"""gemm/wait_free_fold.md, section "When it applies".

line 181 (E1, E4, E7): "... whether a one-launch split pays is a separate question, measured on bf16 GEMMs only: on
N 6144 x K 16384 (30-95 us kernels) with zeroed counters ... Time it against split-K 1 and against a separate
fixed-order reduce at each M you are scored on."
line 189 (unmarked): "The result stays bitwise reproducible if the fold adds in a fixed order (split index), never in
arrival order."

Arms (built by make_variants.py from the delivered gemm_n6144_k16384 kernel, the field kernel of E1/E4; same tiles):
  one-launch split-K, wait-free last-arrival fold, counters zeroed per call (the delivered structure)
  split-K 1 (same tile, no fold)
  split-K, fp32 partials row-major, separate fixed-order reduce (torch sum over splits + copy: two extra launches)
Axes: m (tiles x splits = 256 workgroups at every m; m 256 adds my own row 128x192 split 4) and K (16384, 4096).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__03_when_it_applies", "page": "gemm/wait_free_fold.md",
        "statements": [181, 189]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k16384/bcdd859c59f09017.json"
PLACES = ((16384, (32, 64, 128, 256)), (4096, (64, 128)))
SNR_MIN = 70.0  # delivered kernel's own SNR is 75-76 dB; split-K 1 (one packed round) reads 71.6-72.4
FOLD = "one-launch split-K, wait-free last-arrival fold, zeroed counters"
SK1 = "split-K 1, same tile"
RED = "split-K, separate fixed-order reduce launch"


def _bitwise(kernel, m, k, calls=20):
    import torch
    g = torch.Generator(device="cuda").manual_seed(1)
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, generator=g)
    b = torch.randn((6144, k), device="cuda", dtype=torch.bfloat16, generator=g)
    outs = []
    for _ in range(calls):
        o = torch.empty((m, 6144), device="cuda", dtype=torch.bfloat16)
        kernel.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=o)
        outs.append(o)
    torch.cuda.synchronize()
    return [float((o.view(torch.int16) != outs[0].view(torch.int16)).sum().item()) for o in outs[1:]]


def run():
    points = []
    for K, ms in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": K}, workloads=[{"m": m} for m in ms]))
        arms = {FOLD: kb.load_dir(HERE / f"fold_k{K}"), SK1: kb.load_dir(HERE / f"sk1_k{K}"),
                RED: kb.load_dir(HERE / f"reduce_k{K}")}
        for case in task.cases:
            m = int(case.split("=")[1])
            for label, ker in arms.items():
                acc = kb.accuracy(task, ker.run, case)["out"]
                assert acc["snr_db"] >= SNR_MIN and acc["nonfinite_match"], (K, case, label, acc)
            runs = {lab: ker.run for lab, ker in arms.items()}
            control = K == 16384 and m == 64
            if control:
                runs["fold (copy)"] = arms[FOLD].run
            t = kb.time_kernels(task, case, runs)
            place = {"op": "gemm", "n": 6144, "k": K, "m": m, "workgroups": 256}
            points.append(kb.point(place, t[FOLD], t[SK1], labels=(FOLD, SK1), line=181, original=K == 16384))
            points.append(kb.point(place, t[FOLD], t[RED], labels=(FOLD, RED), line=181, original=K == 16384))
            if control:
                points.append(kb.point(place, t[FOLD], t["fold (copy)"], labels=(FOLD, "same, second label"),
                                       line=181, control=True))
        if K == 16384:
            for m in (64, 128):
                for label in (FOLD, RED):
                    diffs = _bitwise(arms[label], m, K)
                    points.append(kb.value({"op": "gemm", "n": 6144, "k": K, "m": m, "arm": label}, diffs,
                                           what="elements differing bitwise from call 1, over 19 repeat calls (statement: 0)",
                                           claimed=None, unit="elements", line=189))
    return {"points": points,
            "finding": "one-launch fold vs split-K 1 vs separate reduce at N 6144, K 16384/4096, m 32-256; "
                       "bitwise repeatability of the fixed-order fold"}

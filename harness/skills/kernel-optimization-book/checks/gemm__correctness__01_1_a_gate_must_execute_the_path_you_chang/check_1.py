"""gemm/correctness.md, section "1. A gate must execute the path you changed".

line 48: "Coverage first, repetition second. ... A path the gate never runs shows up as a stable, clean number that
  looks exactly like a pass, and running the gate more times cannot change that. A gate whose shapes gave the kernel
  only one or two K blocks made the runtime dispatcher take the short branch, so the steady-state loop never ran."
line 52 (E1): "A steady-state bug in a grouped MXFP4 GEMM passed repeatedly at 55.09 dB; with four times the K the
  same code read 19.40 dB on one of its two weight-gradient GEMMs (55.46 dB on the other)."
line 57: "Include the operands production feeds: padded or strided rows ... A probe that only uses contiguous
  tensors never reaches the strided branch."
line 72: "The deepest branch of every runtime choice (the largest split factor, ...). Pick a shape large enough to
  force it."

E1's kernel (a training grouped MXFP4 wgrad GEMM) is not on this machine. The general relation is measured on a
delivered FlyDSL bf16 GEMM (gemm_n1024_k4096/8558eb8e9b001462), on its plain register-pipelined launcher
(_build_launcher: two-tile prologue, steady loop `range(0, kq-2, 2)`, intra-WG split-K fold when SPLIT_K > 1),
which the builder takes at an M that is in none of its exact-M tables (here m=384 and m=100). Two copies of the
source carry one injected bug each (see the diffs against clean/kernel.py):
  steady_fill_bug: the steady loop's second stage reloads tile k+1 instead of k+2 (runs only when kq >= 4);
  fold_bug: the split-K fold drops the last wave's partial (runs only when SPLIT_K > 1, i.e. m <= 128 here).
Readings are SNR in dB against the op's baseline on AKLR's inputs (kb.accuracy), 3 calls per place.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "gemm__correctness__01_1_a_gate_must_execute_the_path_you_chang", "page": "gemm/correctness.md",
        "statements": [48, 52, 57, 72]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
N = 1024


def _snr(task, run, case, calls=3):
    out = []
    for _ in range(calls):
        rep = kb.accuracy(task, run, case)
        out.append(min(v["snr_db"] for v in rep.values()))
    return [min(x, 200.0) for x in out]  # inf (bitwise equal) is written as 200 dB


def _axes(case):
    return {k: int(float(v)) for k, v in (p.split("=") for p in case.split(","))}


def run():
    import torch

    points = []
    clean = kb.load_dir(HERE / "clean")
    steady = kb.load_dir(HERE / "steady_fill_bug")
    fold = kb.load_dir(HERE / "fold_bug")

    # --- lines 48/52: steady-state bug against K blocks (block_k=64 at m=384, kq = K/64)
    for k in (128, 256, 1024, 4096):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": k}, workloads=[{"m": 384}]))
        for case in task.cases:
            m = _axes(case)["m"]
            kq = k // 64
            place = {"op": "gemm", "m": m, "n": N, "k": k, "k_blocks": kq, "steady_trips": max(0, (kq - 2) // 2)}
            for label, kern in (("clean register pipeline", clean), ("steady-loop fill bug", steady)):
                points.append(kb.value({**place, "arm": label}, kb._at_case(_snr(task, kern.run, case), case),
                                       what=f"SNR dB, {label}", unit="dB", line=52, original=False))

    # --- line 72: split-K fold bug against the M that selects SPLIT_K (m<=128: SPLIT_K=4; m=384: SPLIT_K=1)
    for m, k in ((100, 1024), (100, 4096), (384, 4096)):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": k}, workloads=[{"m": m}]))
        for case in task.cases:
            split_k = 4 if m <= 128 else 1
            place = {"op": "gemm", "m": m, "n": N, "k": k, "split_k": split_k}
            for label, kern in (("clean register pipeline", clean), ("split-K fold bug", fold)):
                points.append(kb.value({**place, "arm": label}, kb._at_case(_snr(task, kern.run, case), case),
                                       what=f"SNR dB, {label}", unit="dB", line=72, original=False))

    # --- line 57: the clean kernel on a row-strided A (rows padded by 64 elements), against fp32 torch
    for m, k in ((384, 1024), (100, 1024)):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        readings = {"contiguous A": [], "row-strided A (ld = k+64)": []}
        with kb.card():
            for rep in range(3):
                g = torch.Generator(device="cuda").manual_seed(rep)
                wide = torch.randn(m, k + 64, device="cuda", generator=g).to(torch.bfloat16)
                b = torch.randn(N, k, device="cuda", generator=g).to(torch.bfloat16)
                ref = wide[:, :k].float() @ b.float().t()
                for label, a in (("contiguous A", wide[:, :k].contiguous()), ("row-strided A (ld = k+64)", wide[:, :k])):
                    out = torch.empty(m, N, dtype=torch.bfloat16, device="cuda")
                    try:
                        clean.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
                        torch.cuda.synchronize()
                        d = (out.double() - ref.double())
                        noise = float((d * d).sum()); sig = float((ref.double() ** 2).sum())
                        snr = 200.0 if noise == 0 else 10 * __import__("math").log10(sig / noise)
                        snr = snr if snr == snr else -200.0  # NaN -> -200
                    except Exception as exc:  # a refusal is also a reading: -300 dB
                        print("strided call raised:", type(exc).__name__, str(exc)[:200])
                        snr = -300.0
                    readings[label].append(min(snr, 200.0))
        for label, vals in readings.items():
            points.append(kb.value({"op": "gemm", "m": m, "n": N, "k": k, "arm": f"clean register pipeline, {label}"},
                                   kb._at_case(vals, case), what=f"SNR dB vs fp32 torch, {label}", unit="dB",
                                   line=57, original=False))

    # --- ruler control: the clean kernel against itself, timed, at one place
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": N, "k": 4096}, workloads=[{"m": 384}]))
    case = task.cases[0]
    times = kb.time_kernels(task, case, {"clean A": clean.run, "clean B": clean.run})
    points.append(kb.point({"op": "gemm", "m": 384, "n": N, "k": 4096}, times["clean A"], times["clean B"],
                           labels=("clean register pipeline", "clean register pipeline (again)"),
                           control=True, line=48))
    return {"points": points, "finding": "see the per-place SNR values: an injected steady-loop bug is invisible "
                                         "(clean SNR, identical on every call) at kq=2 and visible from kq>=4; an "
                                         "injected split-K fold bug is invisible at an M whose config has SPLIT_K=1."}

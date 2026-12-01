"""Shared by the checks of this order: the GEMM task at a place and the Triton GEMM's arms."""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
_KERNEL = None


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = kb.load_dir(HERE / "tgemm")
    return _KERNEL


def arms(cfgs):
    k = kernel()
    return {name: (lambda c=c, **call: k.run(**call, **c)) for name, c in cfgs.items()}


def measure(m, n, k, cfgs, notes, rounds=16):
    """Every arm checked against the baseline's output, then timed on the same tensors. Returns (readings, case)."""
    task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    case = task.cases[0]
    runs = arms(cfgs)
    worst = float("inf")
    for name, run in runs.items():
        acc = kb.accuracy(task, run, case)["out"]
        # every order sums K in the same order; held to 50 dB against the baseline (bitwise equal where it also is)
        assert acc["snr_db"] > 50.0, (m, n, k, name, acc)
        worst = min(worst, acc["snr_db"])
    notes.append(f"m={m} n={n} k={k}: {len(runs)} arms, lowest SNR against the baseline {worst} dB")
    return kb.time_kernels(task, case, runs, rounds=rounds), case


def measure_all(specs, notes, rounds=16):
    """``measure`` for several places in ONE timing call (every round reads every arm of every place, each on its
    own place's tensors): the ruler's per-round wait is paid once, not once a place. ``specs`` is a list of
    (key, m, n, k, cfgs). Returns {key: {label: readings}}, all paired by round."""
    runs, task0 = {}, None
    for key, m, n, k, cfgs in specs:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        task0 = task0 or task
        case = task.cases[0]
        worst = float("inf")
        call = task.kernel_call(case)  # the arms of a place share their tensors
        for name, run in arms(cfgs).items():
            acc = kb.accuracy(task, run, case)["out"]
            assert acc["snr_db"] > 50.0, (m, n, k, name, acc)
            worst = min(worst, acc["snr_db"])
            runs[f"{key} | {name}"] = (lambda run=run, call=call: run(**call))
        notes.append(f"m={m} n={n} k={k}: {len(cfgs)} arms, lowest SNR against the baseline {worst} dB")
    t = kb.time_arms(task0, runs, rounds=rounds)
    out = {}
    for label, values in t.items():
        key, name = label.split(" | ", 1)
        out.setdefault(key, {})[name] = values
    return out

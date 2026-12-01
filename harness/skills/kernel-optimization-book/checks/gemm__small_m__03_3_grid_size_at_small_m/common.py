"""Shared by the checks of this order: tasks per shape, the builder variant, accuracy-gated paired timing."""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SNR_MIN = 40.0  # the delivered kernel reads 47-48 dB against the baseline at n1024 k7168 m 8-32
_TASKS = {}
_SKW = None


def skw():
    global _SKW
    if _SKW is None:
        _SKW = kb.load_dir(os.path.join(HERE, "skw"))
    return _SKW


def task(n, k, m):
    key = (n, k, m)
    if key not in _TASKS:
        _TASKS[key] = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    return _TASKS[key]


def race(n, k, m, arms, rounds=16):
    """arms: {label: (cfg, pad)}; every arm checked against the baseline first, then timed in paired rounds."""
    t = task(n, k, m)
    case = f"m={m}"
    runs = {}
    for label, (cfg, pad) in arms.items():
        run = skw().make_run(cfg, pad)
        acc = kb.accuracy(t, run, case)["out"]
        assert acc.get("snr_db", 0) >= SNR_MIN, (label, n, k, m, acc)
        runs[label] = run
    return kb.time_kernels(t, case, runs, rounds=rounds)

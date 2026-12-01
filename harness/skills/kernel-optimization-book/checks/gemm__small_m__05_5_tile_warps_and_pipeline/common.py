"""Shared by the checks of this order: tasks per shape, aiter's FlyDSL HGEMM at any configuration (its builder's
knobs: tile, block_k, stages, split-K, waves along M / N / K), the delivered n1024_k7168 builder (skw: waves split
K over a TM x TN tile with a private R-slot LDS ring per wave; GEMV), accuracy-gated paired timing."""
import functools
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SNR_MIN = 40.0  # the delivered n1024_k7168 kernel reads 47-48 dB against the baseline at m 8-32
_TASKS = {}


@functools.lru_cache(maxsize=None)
def skw():
    return kb.load_dir(os.path.join(HERE, "skw"))


def task(n, k, m):
    key = (n, k, m)
    if key not in _TASKS:
        _TASKS[key] = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    return _TASKS[key]


def hgemm(block_m, block_n, block_k, stages, split_k=1, m_waves=1, n_waves=2, k_waves=1, policy="ft"):
    """aiter's FlyDSL HGEMM (B row-major (N, K) through an LDS ring shared by the workgroup's waves; split-K > 1
    reduces with atomics in the same launch) as a run() of the op."""
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

    cfg = dict(block_m=block_m, block_n=block_n, block_k=block_k, stages=stages, split_k=split_k,
               m_waves=m_waves, n_waves=n_waves, k_waves=k_waves, policy=policy)

    def run(*, a, b, trans_b, bias, out_dtype, out):
        flydsl_hgemm(a, b, out=out, **cfg)
    return run


def hname(block_m, block_n, block_k, stages, split_k=1, m_waves=1, n_waves=2, k_waves=1, **_):
    return f"t{block_m}x{block_n}x{block_k} stages {stages} split-K {split_k} waves {m_waves}x{n_waves}x{k_waves}"


def check(n, k, m, runs):
    """Every arm's SNR against the baseline; an arm under SNR_MIN raises. An arm whose builder refuses the
    configuration (an assert, LDS over capacity) is dropped from ``runs`` and reported as such."""
    t = task(n, k, m)
    snr = {}
    for label, run in list(runs.items()):
        try:
            acc = kb.accuracy(t, run, f"m={m}")["out"]
        except (AssertionError, ValueError) as error:
            snr[label] = f"not built: {type(error).__name__} {str(error)[:80]}"
            del runs[label]
            continue
        assert acc.get("snr_db", 0) >= SNR_MIN, (label, n, k, m, acc)
        snr[label] = acc["snr_db"]
    return snr


def race(n, k, m, runs, rounds=16):
    runs = dict(runs)
    snr = check(n, k, m, runs)
    return kb.time_kernels(task(n, k, m), f"m={m}", runs, rounds=rounds), snr

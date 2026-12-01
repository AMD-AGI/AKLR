"""Shared by check_2 and check_3: the gemm task at any shape, aiter's FlyDSL HGEMM at any configuration (its
builder's knobs: tile, block_k, stages, split-K, waves along M / N / K), accuracy-gated paired timing."""
import math
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SNR_MIN = 40.0  # delivered bf16 GEMMs read 45-50 dB against the baseline; a wrong tile reads far below
_TASKS = {}


def task(n, k, m):
    key = (n, k, m)
    if key not in _TASKS:
        _TASKS[key] = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    return _TASKS[key]


def hgemm(cfg):
    """aiter's FlyDSL HGEMM as a run() of the op (split-K > 1 reduces with atomics in the same launch)."""
    from aiter.ops.flydsl.gemm_kernels import flydsl_hgemm

    def run(*, a, b, trans_b, bias, out_dtype, out):
        flydsl_hgemm(a, b, out=out, **cfg)
    return run


def grid(cfg, m, n):
    return math.ceil(m / cfg["block_m"]) * math.ceil(n / cfg["block_n"]) * cfg.get("split_k", 1)


def name(cfg, m, n):
    return (f"{cfg['block_m']}x{cfg['block_n']}x{cfg['block_k']} st{cfg['stages']} split-K {cfg.get('split_k', 1)} "
            f"({grid(cfg, m, n)} WG)")


def race(n, k, m, cfgs, rounds=16):
    """{label: cfg} -> (times {label: us list}, snr {label: dB}); an arm under SNR_MIN raises, an arm the builder
    refuses is left out of the times."""
    t = task(n, k, m)
    runs, snr = {}, {}
    for label, cfg in cfgs.items():
        run = hgemm(cfg)
        try:
            acc = kb.accuracy(t, run, f"m={m}")["out"]
        except (AssertionError, ValueError) as error:  # the builder refuses this configuration at this shape
            snr[label] = f"not built: {str(error)[:80]}"
            continue
        assert acc.get("snr_db", 0) >= SNR_MIN, (label, n, k, m, acc)
        snr[label] = round(acc["snr_db"], 1)
        runs[label] = run
    return kb.time_kernels(t, f"m={m}", runs, rounds=rounds), snr

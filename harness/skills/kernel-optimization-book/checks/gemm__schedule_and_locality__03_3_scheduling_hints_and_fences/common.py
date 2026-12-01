"""Shared helpers of this order's checks: a task at any m, an accuracy gate, and a race of named arms."""
import math
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"


def variant(name):
    return kb.load_dir(HERE / "variants" / name)


def task(template, n, k, ms):
    return kb.Task(kb.schema_text(template, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))


def snr(task_, run, case):
    rep = kb.accuracy(task_, run, case)
    return min(v.get("snr_db", -math.inf) for v in rep.values())


def race(task_, case, arms, notes, min_snr=40.0):
    """Times the arms whose output matches the baseline (SNR >= min_snr dB); notes gets one line per arm."""
    good = {}
    for label, run in arms.items():
        try:
            s = snr(task_, run, case)
        except Exception as e:  # a variant that does not build or run is reported, not timed
            notes.append(f"{case} {label}: failed: {type(e).__name__}: {str(e)[:300]}")
            continue
        notes.append(f"{case} {label}: snr {s:.1f} dB")
        if s >= min_snr:
            good[label] = run
    return kb.time_kernels(task_, case, good) if good else {}

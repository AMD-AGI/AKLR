"""Shared arms of this order's checks: the two p3 kernels (copies of /shared/ab_kernels/p3A, p3B) at any n, k and
tile. p3A: one FlyDSL four-wave builder (``compiled(m, n, k, **cfg)``). p3B: aiter's FlyDSL builder, a four-wave
multi-stage full tile or an eight-wave two-stage half-tile ping-pong (``make_run(row)``, a row of its _TABLE)."""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
A = kb.load_dir(os.path.join(HERE, "p3A"))
B = kb.load_dir(os.path.join(HERE, "p3B"))
A_CFG = A._CFG
B_ROW = B._TABLE


def a_run(cfg):
    """p3A's builder on one knob set, at the call's own m, n, k."""
    import flydsl.expr as fx
    import torch

    def run(*, a, b, trans_b, bias, out_dtype, out):
        fn, ws = A.compiled(a.shape[0], b.shape[0], a.shape[1], **cfg)
        w = torch.empty((ws,), dtype=torch.float32, device=a.device) if ws else out
        fn(a, b, out, w, fx.Stream(torch.cuda.current_stream(a.device)))

    return run


def b_run(row):
    return B.make_run(tuple(row))


def task(n, k, m):
    return kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))


def checked(t, runs, floor_db=60.0):
    """Accuracy of every arm at the task's one case against the baseline: each must reach ``floor_db`` SNR
    (the delivered p3 kernels read 87-96 dB here; a wrong kernel reads below 20)."""
    case = t.cases[0]
    out = {}
    for label, run in runs.items():
        snr = kb.accuracy(t, run, case)["out"].get("snr_db", -1)
        if not snr >= floor_db:
            raise AssertionError(f"{label} at {case}: SNR {snr} dB below {floor_db}")
        out[label] = round(snr, 1)
    return out


def compare(points, place, arms, *, labels, claim, line, original=False, control=False, rounds=16):
    """Time two arms (label -> run) at a place and append the point; returns the snr dict."""
    t = task(place["n"], place["k"], place["m"])
    snr = checked(t, arms)
    times = kb.time_kernels(t, t.cases[0], arms, rounds=rounds)
    a, b = labels
    points.append(kb.point(place, times[a], times[b], labels=labels, claim=claim, original=original,
                           line=line, control=control, snr_db=snr))
    return times


def race(points, place, table_label, arms, *, line, claim="a", rounds=16):
    """Time several arms at one place in the same rounds; one point per other arm against ``table_label``."""
    t = task(place["n"], place["k"], place["m"])
    snr = checked(t, arms)
    times = kb.time_kernels(t, t.cases[0], arms, rounds=rounds)
    for label in arms:
        if label != table_label:
            points.append(kb.point(place, times[table_label], times[label], labels=(table_label, label),
                                   claim=claim, original=True, line=line, snr_db=snr))
    return times

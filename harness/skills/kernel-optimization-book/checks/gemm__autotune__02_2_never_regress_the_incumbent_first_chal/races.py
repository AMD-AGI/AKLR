"""Replays of first-call race timings (the races' own ruler: CUDA events around back-to-back launches, warm cache),
taken under kbcheck's card and quiet blocks so nothing else runs on the GPU. One race = one quiet block.

Protocols (each race starts after `idle_s` seconds of an idle GPU, or after `load_s` seconds of the arm itself):
  fixed_min   Turbo MXFP4 race as the book describes it (FP4:3256-3273): candidates timed in a fixed list order,
              REPS=8 reps, each rep times every candidate over ITERS=20 back-to-back launches, a candidate's score
              is its minimum over the reps. A-vs-A: every candidate is the same call.
  windows     base timed in its own window first (REPS x ITERS launches, score = mean per launch), then the
              candidate in its own window; ratio cand/base.
  palindrome  per rep (base, cand, cand, base), each ITERS launches; ratio = median over reps of (c1+c2)/(b1+b2)
              (`_robust_ab_ratio`, GH:2091).
"""
import statistics
import time

import torch

import kbcheck as kb

ITERS, REPS = 20, 8


def _window(fn, iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters  # us per launch


def _lead(fn, idle_s, load_s):
    torch.cuda.synchronize()
    if load_s:
        end = time.time() + load_s
        while time.time() < end:
            for _ in range(10):
                fn()
            torch.cuda.synchronize()
    elif idle_s:
        time.sleep(idle_s)


def fixed_min(fns, *, idle_s=6.0, load_s=0.0):
    """Scores (min over reps, us) of the candidates in list order."""
    with kb.card(), kb.quiet():
        _lead(fns[0], idle_s, load_s)
        best = [float("inf")] * len(fns)
        for _ in range(REPS):
            for i, fn in enumerate(fns):
                best[i] = min(best[i], _window(fn, ITERS))
    return best


def windows(base, cand, *, idle_s=6.0, load_s=0.0):
    with kb.card(), kb.quiet():
        _lead(base, idle_s, load_s)
        b = _window(base, ITERS * REPS)
        c = _window(cand, ITERS * REPS)
    return b, c


def palindrome(base, cand, *, idle_s=6.0, load_s=0.0):
    with kb.card(), kb.quiet():
        _lead(base, idle_s, load_s)
        ratios, bs, cs = [], [], []
        for _ in range(REPS):
            b1 = _window(base, ITERS)
            c1 = _window(cand, ITERS)
            c2 = _window(cand, ITERS)
            b2 = _window(base, ITERS)
            ratios.append((c1 + c2) / (b1 + b2))
            bs.append((b1 + b2) / 2)
            cs.append((c1 + c2) / 2)
    return statistics.median(bs), statistics.median(cs), statistics.median(ratios)


# ---- the arms and the places -----------------------------------------------------------------------------------

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def hipblaslt_bf16(m, n, k):
    a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(k, n, device="cuda", dtype=torch.bfloat16)
    return lambda: torch.mm(a, b)


def hipblaslt_fp8(m, n, k):
    a = torch.randn(m, k, device="cuda").to(torch.float8_e4m3fn)
    b = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn).t()
    s = torch.tensor(1.0, device="cuda")
    return lambda: torch._scaled_mm(a, b, scale_a=s, scale_b=s, out_dtype=torch.bfloat16)


def flydsl_delivered(m, n=1024, k=7168):
    """The delivered FlyDSL bf16 GEMM (gemm_n1024_k7168) at one m, on AKLR's timing inputs, output checked."""
    task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    impl = kb.load_impl(GEMM)
    case = task.cases[0]
    acc = kb.accuracy(task, impl.run, case)
    call = task.kernel_call(case)
    return (lambda: impl.run(**call)), acc


def run_place(place, fn, *, races, idle_s, line_bias=74, line_count=85, line_window=95, line_pal=106,
              original_fixed=False, original_window=False, clock_task=None):
    """All protocols at one place, `races` A-vs-A races each; returns kbcheck points."""
    fn()
    torch.cuda.synchronize()
    head, slot2, disc2, disc4 = [], [], [], []
    wb, wc, pb, pc, pr, lb, lc = [], [], [], [], [], [], []
    for _ in range(races):
        s = fixed_min([fn, fn, fn, fn], idle_s=idle_s)
        head.append(s[0]); slot2.append(s[1])
        disc2.append(100.0 * (s[1] / s[0] - 1.0))          # >0: the head slot reads faster than slot 2
        disc4.append(100.0 * (min(s[1:]) / s[0] - 1.0))     # >0: the head beats the best of three challengers
        b, c = windows(fn, fn, idle_s=idle_s)
        wb.append(b); wc.append(c)
        b, c, r = palindrome(fn, fn, idle_s=idle_s)
        pb.append(b); pc.append(c); pr.append(r)
        b, c = windows(fn, fn, idle_s=0.0, load_s=idle_s)
        lb.append(b); lc.append(c)
    P = lambda **x: dict(place, **x)
    frac = lambda xs: [sum(xs) / len(xs)]
    pts = [
        kb.point(P(race="fixed order, min of 8 reps x 20, after idle"), head, slot2,
                 labels=("head slot of the list", "slot 2, same GEMM"), claim="tie", original=original_fixed,
                 line=line_bias),
        kb.value(P(race="fixed order, min of 8 reps x 20, after idle"), disc2, what="head-slot discount vs slot 2 (%)",
                 unit="%", original=original_fixed, line=line_bias),
        kb.value(P(race="fixed order, min of 8 reps x 20, after idle", challengers=1, margin=1.005),
                 frac([d < -0.5 for d in disc2]), what="share of A-vs-A races a challenger is adopted at 0.5%",
                 unit="share", original=original_fixed, line=line_count),
        kb.value(P(race="fixed order, min of 8 reps x 20, after idle", challengers=3, margin=1.005),
                 frac([d < -0.5 for d in disc4]), what="share of A-vs-A races a challenger is adopted at 0.5%",
                 unit="share", original=original_fixed, line=line_count),
        kb.point(P(race="separate windows, base first, after idle"), wb, wc,
                 labels=("base, own window, timed first", "candidate, own window, same GEMM"), claim="b",
                 original=original_window, line=line_window),
        kb.value(P(race="separate windows, base first, after idle"), [100.0 * (c / b - 1.0) for b, c in zip(wb, wc)],
                 what="candidate over base (%)", unit="%", claimed=-1.22 if original_window else None,
                 original=original_window, line=line_window),
        kb.value(P(race="separate windows, base first, after idle", margin=1.015),
                 frac([c * 1.015 < b for b, c in zip(wb, wc)]), what="share of A-vs-A races adopted at 1.5%",
                 unit="share", claimed=5 / 12 if original_window else None, original=original_window,
                 line=line_window),
        kb.point(P(race="palindrome (b,c,c,b) x 8, after idle"), pb, pc,
                 labels=("base, palindrome", "candidate, palindrome, same GEMM"), claim="tie",
                 original=original_window, line=line_pal),
        kb.value(P(race="palindrome (b,c,c,b) x 8, after idle", margin=1.015),
                 frac([r * 1.015 < 1.0 for r in pr]), what="share of A-vs-A races adopted at 1.5%", unit="share",
                 original=original_window, line=line_pal),
        kb.value(P(race="palindrome (b,c,c,b) x 8, after idle"), [100.0 * (r - 1.0) for r in pr],
                 what="candidate over base (%)", unit="%", original=original_window, line=line_pal),
        kb.point(P(race="separate windows, base first, after load"), lb, lc,
                 labels=("base, own window, timed first", "candidate, own window, same GEMM"), claim="tie",
                 original=original_window, line=line_window),
        kb.value(P(race="separate windows, base first, after load", margin=1.015),
                 frac([c * 1.015 < b for b, c in zip(lb, lc)]), what="share of A-vs-A races adopted at 1.5%",
                 unit="share", original=original_window, line=line_window),
    ]
    if clock_task is not None:  # the ruler's floor at this place: the same call twice on AKLR's graph timer
        t = kb.time_arms(clock_task, {"x": fn, "x again": fn})
        pts.append(kb.point(P(ruler="aklr graph, cold cache"), t["x"], t["x again"], labels=("same GEMM", "same GEMM again"),
                            control=True, line=line_window))
    return pts

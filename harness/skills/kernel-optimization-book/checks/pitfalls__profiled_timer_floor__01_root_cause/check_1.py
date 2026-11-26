"""pitfalls/profiled_timer_floor.md, "Root cause", line 30 (E1-E5):

"With kernel times read from Kineto and `GPU_FORCE_QUEUE_PROFILING=1` set in the measuring process, the empty kernel
read 4.19 us (E1). CUDA-event timing of back-to-back replays in a process that still forced queue profiling held the
bmm at 4.1-4.3 us, one kernel per call (E3); with queue profiling not forced, the same bmm read 1.70 against 2.59 us
(E2). The 4 us is those rulers' reading, not a cost a deployment pays per kernel. One kernel tracer built on
rocprofiler-sdk, which does not force queue profiling, still has a floor: spin kernels of 1.8-3.5 us back to back
read 4.40-4.56 us on it, and from about 5.4 us up within 0.08 us of their back-to-back time (E4). The bmm against
aiter's baseline read 1.13x on it where back-to-back timing gives 1.50x (E5)."

Three rulers on the same arms (arms.py): (1) kbcheck's own, AKLR's rocprofiler-sdk kernel tracer over graph replays
with a cache flush before each call (the tracer of E4/E5); (2) back-to-back: R=100 calls captured in one CUDA graph
without flushes, replayed between CUDA events, in a child process that does not register AKLR's tracer (b2b.py);
(3) the same child with GPU_FORCE_QUEUE_PROFILING=1. The children run while this process holds the card and keeps
the pad quiet. Kineto (E1) is not built here.
"""
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/exp")
sys.path.insert(0, str(HERE))
import kbcheck as kb  # noqa: E402

META = {"order": "pitfalls__profiled_timer_floor__01_root_cause", "page": "pitfalls/profiled_timer_floor.md",
        "statements": [30]}

EMPTY, CAND, BASE = "empty kernel (1-element zero_)", "bmm delivered (flydsl)", "bmm aiter baseline"


def child(force: bool) -> dict:
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    env.pop("GPU_FORCE_QUEUE_PROFILING", None)
    if force:
        env["GPU_FORCE_QUEUE_PROFILING"] = "1"
    with kb.card(), kb.quiet():
        done = subprocess.run([sys.executable, str(HERE / "b2b.py")], env=env, capture_output=True, text=True,
                              timeout=600)
    for line in done.stdout.splitlines():
        if line.startswith("B2B "):
            return json.loads(line[4:])
    raise RuntimeError(f"b2b child failed: {done.stderr[-2000:]}")


def run():
    import arms as A

    task = A.bmm_task()
    arms = A.make_arms(task)
    delivered = kb.load_impl(A.BMM)
    acc = {case: kb.accuracy(task, delivered.run, case) for case in task.cases}
    snr = min(v.get("snr_db", -1) for a in acc.values() for v in a.values())
    if not snr > 30:  # bf16 GEMM against the CK baseline on the same inputs
        raise RuntimeError(f"bmm delivered kernel inaccurate: {acc}")
    clean, forced = child(False), child(True)
    tracer = kb.time_arms(task, {**arms, "empty kernel, second label": arms[EMPTY]}, rounds=16)
    points = []
    op = {"op": "timer floor", "ruler_a": "back-to-back CUDA events, clean", "ruler_b": "AKLR rocprofiler-sdk tracer"}
    points.append(kb.point({**op, "arm": "empty kernel"}, tracer[EMPTY], tracer["empty kernel, second label"],
                           labels=("empty kernel, tracer", "empty kernel, tracer, second label"), control=True))
    for label in arms:
        if label.startswith("bmm"):
            continue
        b2b = clean["times"][label]
        med = statistics.median(b2b)
        place = {**op, "arm": label}
        short = med < 4.4
        claim = "a" if short else "tie" if med >= 5.4 else None
        # unpaired lists (8 back-to-back vs 16 tracer readings): one wins only when all its readings are below
        points.append(kb.point(place, b2b, tracer[label], labels=("back-to-back, clean process", "tracer"),
                               claim=claim, original=label.startswith("spin") and 1.8 <= med <= 3.5,
                               b2b_us=round(med, 2)))
        if label == EMPTY:
            points.append(kb.value(place, tracer[label], what="tracer reading of the empty kernel", claimed=4.42,
                                   tolerance_pct=5, original=True))
            points.append(kb.value(place, b2b, what="back-to-back reading of the empty kernel, clean", claimed=1.61,
                                   tolerance_pct=10, original=True))
        elif short:
            points.append(kb.value(place, tracer[label], what="tracer reading of a spin kernel shorter than 4.4 us",
                                   claimed=4.48, tolerance_pct=3, original=1.8 <= med <= 3.5))
        else:
            # the statement: within 0.08 us of the back-to-back time; 0.04 +- 100% is the band 0..0.08 us
            points.append(kb.value(place, [t - med for t in tracer[label]],
                                   what="tracer minus back-to-back median (statement: 0 to 0.08)", claimed=0.04,
                                   tolerance_pct=100, original=med >= 5.4))
        points.append(kb.value(place, forced["times"][label],
                               what="back-to-back reading, GPU_FORCE_QUEUE_PROFILING=1"))
    for m in A.MS:
        cand, base, orig = f"{CAND} m={m}", f"{BASE} m={m}", m == 8
        bmm = {"op": "bmm", "n": 128, "k": 512, "batch": 12, "m": m}
        labels = ("delivered flydsl bmm", "aiter CK baseline")
        tr = {**bmm, "ruler": "AKLR rocprofiler-sdk tracer"}
        points.append(kb.point(tr, tracer[cand], tracer[base], labels=labels, claim="a" if orig else None,
                               original=orig))
        points.append(kb.value(tr, [b / a for a, b in zip(tracer[cand], tracer[base])],
                               what="baseline over delivered", claimed=1.13 if orig else None, unit="x",
                               tolerance_pct=5, original=orig))
        points.append(kb.value(tr, tracer[cand], what="delivered bmm time", claimed=4.30 if orig else None,
                               tolerance_pct=10, original=orig))
        points.append(kb.value(tr, tracer[base], what="baseline bmm time", claimed=4.85 if orig else None,
                               tolerance_pct=10, original=orig))
        for name, rec, claim, ratio, t in (("back-to-back CUDA events, clean", clean, "a", 1.50, 1.70),
                                           ("back-to-back CUDA events, GPU_FORCE_QUEUE_PROFILING=1", forced,
                                            "tie", 1.00, 4.09)):
            a, b = rec["times"][cand], rec["times"][base]
            place = {**bmm, "ruler": name}
            points.append(kb.point(place, a, b, labels=labels, claim=claim if orig else None, original=orig))
            points.append(kb.value(place, [y / x for x, y in zip(a, b)], what="baseline over delivered",
                                   claimed=ratio if orig else None, unit="x", tolerance_pct=5, original=orig))
            points.append(kb.value(place, a, what="delivered bmm time", claimed=t if orig else None,
                                   tolerance_pct=10, original=orig))
            points.append(kb.value(place, b, what="baseline bmm time", original=orig))
    facts = {k: v for k, v in clean.items() if k != "times"}, {k: v for k, v in forced.items() if k != "times"}
    return {"points": points, "accuracy": acc, "child_facts": facts,
            "finding": ("AKLR's rocprofiler-sdk tracer reads any kernel shorter than about 4.4 us back to back at "
                           "4.26-4.51 us and longer ones about 2% (0.1-0.3 us) above their back-to-back time; "
                           "GPU_FORCE_QUEUE_PROFILING=1 puts a 3.9-4.2 us floor under back-to-back CUDA events; "
                           "the bmm N128 K512 m=8 ratio reads 1.16x, 1.49x and 1.0x on the three rulers")}

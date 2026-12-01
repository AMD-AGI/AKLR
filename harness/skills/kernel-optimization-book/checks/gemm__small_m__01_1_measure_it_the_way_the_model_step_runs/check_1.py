"""gemm/small_m.md §1 "Measure it the way the model step runs it", line 59 (E1, E2):

"B is cold in a step that touches each weight once (as decode does): it streams tens of GB between visits, while a
benchmark that replays one weight keeps it in the 256 MB MALL/L2. The same kernel read 30.7 µs replayed and 45.1 µs
in the real step, and the ranking of configurations flipped. Configurations chosen on a replayed weight were later
measured to cost the step 3.3%."

Measured here: each kernel read cold (AKLR's ruler, 1 GiB flushed before every call) and hot (the same graph
without the flush: one weight replayed, see hotcold.py), both in the same paired rounds; and the ranking of two
kernels of one shape under each ruler. Places along B's size against L2 (4 MiB) and MALL (256 MiB) and along m.
"""
import os
import sys

sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import hotcold

META = {"order": "gemm__small_m__01_1_measure_it_the_way_the_model_step_runs", "page": "gemm/small_m.md",
        "statements": [59]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
HERE = os.path.dirname(os.path.abspath(__file__))
AB = HERE + "/"  # p1A, p1B: copies of /shared/ab_kernels/p1A, p1B

# (n, k, m, (label X, source X), (label Y, source Y)); source "baseline" is aiter's gemm_a16w16 (the deployed entry)
PLACES = [
    (6144, 16384, 8, ("delivered FlyDSL n6144 k16384 (B strip, 12-deep ring)",
                      IMPLS + "gemm_n6144_k16384/bcdd859c59f09017.json"),
     ("aiter gemm_a16w16", "baseline"),
     ("same builder, B strip, 4-deep ring", HERE + "/n6144_k16384_skinny_4stages"),
     ("same builder, 32x96 tiles split-K 4", HERE + "/n6144_k16384_splitk4_tiles")),
    (6144, 16384, 64, ("delivered FlyDSL n6144 k16384", IMPLS + "gemm_n6144_k16384/bcdd859c59f09017.json"),
     ("aiter gemm_a16w16", "baseline")),
    (6144, 30720, 8, ("delivered FlyDSL n6144 k30720", IMPLS + "gemm_n6144_k30720/808f4bdd568c6219.json"),
     ("aiter gemm_a16w16", "baseline")),
    (896, 7168, 1, ("p1A dot2 GEMV", AB + "p1A"), ("p1B 4x4x128 ring, no K split", AB + "p1B")),
    (896, 7168, 64, ("p1A split-K ring, XCD-local fold", AB + "p1A"), ("p1B split-K ring, device fold", AB + "p1B")),
    (512, 4096, 1, ("delivered FlyDSL n512 k4096", IMPLS + "gemm_n512_k4096/2b317e922d5da7e6.json"),
     ("aiter gemm_a16w16", "baseline")),
]


def load(source):
    if source == "baseline":
        return None
    return kb.load_impl(source) if source.endswith(".json") else kb.load_dir(source)


def run():
    points, notes = [], []
    cache = {}
    for n, k, m, *variants in PLACES:
        (lx, sx) = variants[0]
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        base = task.contract.baseline.baseline
        call, api = task.kernel_call(case), task.api_call(case)
        fns = {}
        for label, source in variants:
            if source == "baseline":
                fns[label] = (lambda: base(**api))
            else:
                if source not in cache:
                    cache[source] = load(source)
                run_ = cache[source].run
                acc = kb.accuracy(task, run_, case)["out"]
                notes.append(f"n{n} k{k} m{m} {label}: snr {acc['snr_db']:.1f} dB")
                if not acc["snr_db"] > 30:
                    raise RuntimeError(f"{label} wrong at n{n} k{k} m{m}: {acc}")
                fns[label] = (lambda r=run_: r(**call))
        arms = {}
        for label, fn in fns.items():
            arms[f"{label}, cold B"] = hotcold.cold(fn)
            arms[f"{label}, hot B (one weight replayed)"] = hotcold.hot(fn)
        control = n == 6144 and k == 16384 and m == 8
        if control:
            arms[f"{lx}, cold B (copy)"] = hotcold.cold(fns[lx])
        t = kb.time_arms(task, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "B_MiB": round(n * k * 2 / 2**20, 1)}
        original = control
        for label, _ in variants:
            points.append(kb.point({**place, "arm": label}, t[f"{label}, hot B (one weight replayed)"],
                                   t[f"{label}, cold B"], labels=("hot B (one weight replayed)", "cold B"),
                                   claim="a", original=original, line=59))
        for ly, _ in variants[1:]:
            for temp in ("cold B", "hot B (one weight replayed)"):
                points.append(kb.point({**place, "ruler": temp}, t[f"{lx}, {temp}"], t[f"{ly}, {temp}"],
                                       labels=(lx, ly), claim=None, original=original, line=59))
        if control:
            points.append(kb.point(place, t[f"{lx}, cold B"], t[f"{lx}, cold B (copy)"],
                                   labels=(f"{lx}, cold B", f"{lx}, cold B (copy)"), control=True, line=59))
    return {"points": points, "notes": notes,
            "finding": "hot (no flush, one weight replayed) against cold (1 GiB flushed) per kernel, and the "
                       "ranking of two kernels under each ruler, at B from 4 to 360 MiB"}

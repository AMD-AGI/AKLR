"""gemm/datapath.md §7 "Prefetch inside the K loop", lines 241 and 244.

241: "Prefetch pays only when independent work can fill the latency it exposes: next-tile loads, address arithmetic,
     MFMAs that do not depend on the load in flight, epilogue setup that touches no data in flight." (unmarked)
244: "Prefetch hides latency, not capacity. (field, E21) When a grouped GEMM's working set thrashed L2, deeper
     prefetch bought nothing; fix the tile order (schedule_and_locality.md §2) or the footprint."
     E21: a 3-stage B ring with a longer prefetch distance measured +0.05% where eight experts' weights thrashed the
     4 MB per-XCD L2 (grouped GEMM forward, shapes not stated) -- that kernel is not on this machine.

The relation is measured on a Triton bf16 NT GEMM (out = a @ b.T, 256x128x64 tile, 8 waves) whose only changing knobs
are the K-loop pipeline depth (Triton's num_stages: 1 = no prefetch, 2 = next K tile in flight, 3 = two K tiles in
flight) and the tile order (good: xcd_remap over 8 XCDs + GROUP_M 4 bands; thrash: hardware round-robin deal with
GROUP_M 1, so the 8 XCDs share no B columns and each tile row re-streams all of B).
Axes: K steps per tile (2, 8, 16, 64, 128, 256), tile count against 256 CUs (16 .. 2048), B bytes against 4 MiB L2 / 256 MiB MALL.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__datapath__07_7_prefetch_inside_the_k_loop", "page": "gemm/datapath.md",
        "statements": [241, 244]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

GOOD = dict(nx=8, gm=4)
THRASH = dict(nx=1, gm=1)
# (key, m, n, k, {arm: knobs}); arm names carry the structure
PLACES = [
    # large, B 128 MiB >> L2: the place where order decides L2 traffic (the E21-like regime under the thrash order)
    ("big", 8192, 8192, 8192, {"good order, 1 stage": dict(GOOD, stages=1), "good order, 2 stages": dict(GOOD, stages=2),
                               "good order, 3 stages": dict(GOOD, stages=3), "thrash order, 2 stages": dict(THRASH, stages=2),
                               "thrash order, 3 stages": dict(THRASH, stages=3)}),
    # short K: 2 K steps per tile, little for a prefetch to overlap
    ("shortk", 8192, 8192, 128, {"good order, 1 stage": dict(GOOD, stages=1), "good order, 2 stages": dict(GOOD, stages=2),
                                 "good order, 3 stages": dict(GOOD, stages=3), "thrash order, 2 stages": dict(THRASH, stages=2),
                                 "thrash order, 3 stages": dict(THRASH, stages=3)}),
    # 8 K steps, 2048 tiles: bandwidth-bound once the order re-streams A and B
    ("k512", 8192, 8192, 512, {"good order, 1 stage": dict(GOOD, stages=1), "good order, 2 stages": dict(GOOD, stages=2),
                               "good order, 3 stages": dict(GOOD, stages=3), "thrash order, 2 stages": dict(THRASH, stages=2),
                               "thrash order, 3 stages": dict(THRASH, stages=3)}),
    # few tiles (16 << 256 CUs), long K: one workgroup per CU, nothing but the prefetch hides latency
    ("fewtiles", 512, 1024, 16384, {"good order, 1 stage": dict(GOOD, stages=1), "good order, 2 stages": dict(GOOD, stages=2),
                                    "good order, 3 stages": dict(GOOD, stages=3)}),
    # mid: 512 tiles (2 waves of workgroups), B 32 MiB, 64 K steps
    ("mid", 4096, 4096, 4096, {"good order, 1 stage": dict(GOOD, stages=1), "good order, 2 stages": dict(GOOD, stages=2),
                               "good order, 3 stages": dict(GOOD, stages=3), "thrash order, 2 stages": dict(THRASH, stages=2),
                               "thrash order, 3 stages": dict(THRASH, stages=3)}),
    # B 2 MiB fits L2, 16 K steps, 128 tiles
    ("smallB", 4096, 1024, 1024, {"good order, 1 stage": dict(GOOD, stages=1), "good order, 2 stages": dict(GOOD, stages=2),
                                  "good order, 3 stages": dict(GOOD, stages=3)}),
]


def run():
    kern = kb.load_dir(HERE / "tgemm")
    notes, runs, cases, task0 = [], {}, {}, None
    for key, m, n, k, cfgs in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        task0 = task0 or task
        case = task.cases[0]
        cases[key] = (case, n, k)
        call = task.kernel_call(case)  # all arms of a place on the same tensors
        worst = 1e9
        for name, c in cfgs.items():
            fn = (lambda c=c, **kw: kern.run(**kw, **c))
            acc = kb.accuracy(task, fn, case)["out"]
            assert acc["snr_db"] > 50.0, (key, name, acc)   # same K order in every arm; held to 50 dB vs the baseline
            worst = min(worst, acc["snr_db"])
            runs[f"{key} | {name}"] = (lambda fn=fn, call=call: fn(**call))
        notes.append(f"{key} {case} n={n} k={k}: lowest SNR {worst:.1f} dB")
    runs["big | good order, 2 stages (control copy)"] = runs["big | good order, 2 stages"]
    t = kb.time_arms(task0, runs)
    R = lambda key, name: kb._at_case(t[f"{key} | {name}"], cases[key][0]) if hasattr(kb, "_at_case") else t[f"{key} | {name}"]

    def place(key, **extra):
        case, n, k = cases[key]
        m = int(case.split("=")[1])
        return {"op": "gemm", "n": n, "k": k, "m": m, "tile": "256x128x64", **extra}

    points = []
    points.append(kb.point(place("big", order="good"), R("big", "good order, 2 stages"),
                           R("big", "good order, 2 stages (control copy)"),
                           labels=("good order, 2 stages", "good order, 2 stages (copy)"), control=True, line=244))
    for key in [p[0] for p in PLACES]:
        # 241: one K tile in flight against none; the statement: it pays where other work can fill the latency
        points.append(kb.point(place(key, order="good"), R(key, "good order, 2 stages"), R(key, "good order, 1 stage"),
                               labels=("prefetch 1 K tile ahead (2 stages)", "no prefetch (1 stage)"), line=241))
        # 244 contrast: deeper prefetch with a good order
        points.append(kb.point(place(key, order="good"), R(key, "good order, 3 stages"), R(key, "good order, 2 stages"),
                               labels=("prefetch 2 K tiles ahead (3 stages)", "prefetch 1 K tile ahead (2 stages)"),
                               line=244))
    for key in ("big", "mid", "k512", "shortk"):
        # 244: under the L2-thrashing order, deeper prefetch buys nothing (claim tie)
        points.append(kb.point(place(key, order="thrash"), R(key, "thrash order, 3 stages"),
                               R(key, "thrash order, 2 stages"),
                               labels=("thrash order, prefetch 2 K tiles ahead (3 stages)",
                                       "thrash order, prefetch 1 K tile ahead (2 stages)"),
                               claim="tie", original=(key == "big"), line=244))
        # 244: fixing the tile order instead
        points.append(kb.point(place(key, stages=2), R(key, "good order, 2 stages"), R(key, "thrash order, 2 stages"),
                               labels=("xcd-remap + GROUP_M 4 order", "round-robin GROUP_M 1 (thrash) order"),
                               claim="a", line=244))
    return {"points": points, "notes": notes,
            "finding": "pipeline depth (1/2/3 stages) and tile order of one Triton bf16 GEMM, 5 shapes"}

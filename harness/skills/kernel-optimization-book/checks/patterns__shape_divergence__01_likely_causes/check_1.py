"""patterns/shape_divergence.md, section "Likely causes", line 29 (unmarked; points to S10 = gemm/grid_pricing.md:335
and grid_pricing.md section 8):

29: "4. **Carried code.** A boundary variant costs every shape compiled into its module, including shapes that do not
run it (S10; `gemm/grid_pricing.md` §8)."

The relation: the same kernel with a boundary variant compiled in behind a runtime select that is never taken, against
the kernel without the variant, at shapes that never run the variant. The statement says the carried arm is slower.

Arms (carried/kernel.py: p3A's FlyDSL bf16 ring GEMM builder, with the half-N boundary body of the
moe__grouped_tile_pricing__04 check, given a HALF=2 knob):
  - "single body, no variant"                         HALF=0
  - "half-N boundary body carried, never selected"    HALF=2: the variant body (half the fragment columns'
    MFMAs and LDS reads skipped) and its per-wave readfirstlane branch are in the binary; the predicate compares the
    tile's N offset with one past the last block, so no wave ever takes it.
Two layouts: "cols" (128x96 tile, 4x1 waves, the variant inside every wave) and "waves" (128x192, 2x2 waves, the
variant on the last N-wave column).
Axes: m (tile count against 256 CUs: 0.5 to 8 rounds), K steps per tile (16 to 64), n.
The delivered kernels' gemm template only gives the op's task; the baseline is not an arm.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "patterns__shape_divergence__01_likely_causes",
        "page": "patterns/shape_divergence.md", "statements": [29]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
# (layout, n, k, m)
PLACES = [("cols", 3072, 1024, 512), ("cols", 3072, 1024, 2048), ("cols", 3072, 1024, 8192),
          ("cols", 3072, 4096, 1024), ("cols", 6144, 1536, 256), ("waves", 3072, 1024, 2048)]
TILE = {"cols": (128, 96), "waves": (128, 192)}
NO = "single body, no variant"
CARRIED = "half-N boundary body carried, never selected"


def run():
    mod = kb.load_dir(HERE / "carried")
    points, notes = [], []
    for layout, n, k, m in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        assert case == f"m={m}", case
        arms = {NO: (lambda layout=layout, **kw: mod.run(layout=layout, half=0, **kw)),
                CARRIED: (lambda layout=layout, **kw: mod.run(layout=layout, half=2, **kw))}
        control = (layout, n, k, m) == ("cols", 3072, 1024, 2048)
        if control:
            arms[NO + " (again)"] = arms[NO]
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)["out"]
            notes.append(f"{layout} n={n} k={k} m={m} {label}: snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] > 40, (label, acc)
        t = kb.time_kernels(task, case, arms)
        bm, bn = TILE[layout]
        tiles = -(-m // bm) * -(-n // bn)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tiles": tiles, "k_steps": k // 64,
                 "kernel": f"flydsl bf16 ring {bm}x{bn} {layout}"}
        # line 29: the carried variant costs the shape that never runs it -> the no-variant arm (b) is faster
        points.append(kb.point(place, t[CARRIED], t[NO], labels=(CARRIED, NO), claim="b", original=False, line=29))
        if control:
            points.append(kb.point(place, t[NO], t[NO + " (again)"], labels=(NO, "same arm again"),
                                   control=True, line=29))
    return {"points": points, "notes": notes,
            "finding": "FlyDSL ring GEMM with a never-selected half-N boundary body against the same kernel without it"}

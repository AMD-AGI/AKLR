"""flydsl/kernels/flydsl_authoring_method.md, section "The one rule", line 20 (no evidence cited):
"Do structural work in early patches and fall back to tuning in later ones. A kernel whose structure is wrong
cannot be tuned into a good one — you will just find the best member of a bad family."

Measured on the delivered bf16 GEMM gemm_n1024_k7168 (339a1e8f35d37e20), which carries two structures: a dot2
GEMV (one output column per wave, B read once for all rows; served at m 1, 2) and 'skw', an MFMA tile whose waves
split K over an LDS ring (served at m >= 4, with a config table (W, TN, R, TM, TME, ROT)). fam/kernel.py is that
source plus make_run(kind, cfg), which builds either structure at any config without the shape guard.
Per place: right structure (best member) vs wrong structure (best member found in a sweep of 8 configs, fixed
here); best vs worst config of skw (the tuning spread); the served structure vs aiter's baseline.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "flydsl__kernels__flydsl_authoring_method__00_the_one_rule",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [20]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent

# best and worst skw config per m, from a sweep of 8 configs (W,TN,R[,TM,TME,ROT]) on 2026-11-27
SKW_BEST = {1: (4, 4, 8), 2: (4, 4, 8), 4: (4, 4, 8), 8: (4, 4, 6), 32: (4, 8, 6, 16, None, 1)}
SKW_WORST = (4, 16, 4, 32, None, 27)   # the m=128 config: 32x16 tiles
NAME = {(4, 4, 8): "skw 16x4 tile, 4 waves split K, ring 8", (4, 4, 6): "skw 16x4 tile, 4 waves split K, ring 6",
        (4, 8, 6, 16, None, 1): "skw 16x8 tile, 4 waves split K, ring 6",
        SKW_WORST: "skw 32x16 tile, 4 waves split K, ring 4"}
GEMV = "dot2 GEMV, one column per wave"


def run():
    fam = kb.load_dir(HERE / "fam")
    ms = [1, 2, 4, 8, 32]
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": m} for m in ms]))
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m, "dtype": "bf16"}
        arms = {"best": fam.make_run("skw", SKW_BEST[m]), "worst": fam.make_run("skw", SKW_WORST)}
        if m <= 8:
            arms["gemv"] = fam.make_run("gemv")
        if m == 1:
            arms["gemv2"] = fam.make_run("gemv")
        for label, r in arms.items():
            snr = kb.accuracy(task, r, case)["out"]["snr_db"]
            notes.append(f"{case} {label} snr {snr:.1f} dB")
            assert snr > 40, (case, label, snr)
        t = kb.time_kernels(task, case, arms, baseline=True)
        best, worst = NAME[SKW_BEST[m]], NAME[SKW_WORST]
        if m <= 2:   # served structure: GEMV; the wrong family's best member: tuned skw
            points.append(kb.point(place, t["gemv"], t["best"], labels=(GEMV, best), claim="a",
                                   original=True, line=20, test="right structure vs wrong structure, tuned"))
        elif m <= 8:
            points.append(kb.point(place, t["best"], t["gemv"], labels=(best, GEMV), claim="a",
                                   original=True, line=20, test="right structure vs wrong structure, tuned"))
        points.append(kb.point(place, t["best"], t["worst"], labels=(best, worst), claim=None, line=20,
                               test="tuning spread inside skw"))
        served = "gemv" if m <= 2 else "best"
        points.append(kb.point(place, t[served], t["baseline"], labels=(GEMV if m <= 2 else best, "aiter baseline"),
                               claim=None, line=20, test="served structure vs aiter"))
        if m == 1:
            points.append(kb.point(place, t["gemv"], t["gemv2"], labels=(GEMV, GEMV + " (again)"),
                                   control=True, line=20))
    return {"points": points, "notes": notes,
            "finding": "structure gap (GEMV vs tuned skw) against the tuning spread inside skw, per m"}

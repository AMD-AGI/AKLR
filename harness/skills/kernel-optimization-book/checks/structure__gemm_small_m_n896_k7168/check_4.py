"""The page's side of statement 1, order structure__gemm_small_m_n896_k7168: small_m.md (lines 287-301, E123) says that
at N 1024, K 7168 a GEMV (A and B loaded to registers, one output column per wave) beat the per-wave LDS-ring kernel
skw(4,4,8) at m 1 (4.48 against 5.02 us) and m 2 (4.89 against 5.13); the candidate statement 1 says a ring of four
waves without K split (p1B) beats a dot2 GEMV at m 1, 2 at N 896. Here the book's own two arms are read at N 1024 and
N 896, beside p1B's ring.

Arms:
  GEMV, one column per wave: the delivered gemm_n1024_k7168/339a1e8f35d37e20 kernel's m 1, 2 path (n1024k/, its N
        guard widened to 896, nothing else): 4 waves a workgroup, each wave one output column over the whole K
  skw(4,4,8): the same kernel's m-4 structure (4 waves split K over a 16x4 tile, 8-slot ring per wave) forced at m 1, 2
  ring 4x4x128 (p1B): 4 waves split K over a 4x4 tile, block_k 128, 8 stages
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "structure__gemm_small_m_n896_k7168", "page": "gemm/small_m.md", "statements": [1]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
GEMV = "GEMV, one output column per wave, whole K (delivered n1024 kernel)"
SKW = "skw(4,4,8): 4 waves split K over a 16x4 tile, LDS ring per wave (delivered n1024 kernel)"
RING = "ring 4x4x128, 4 waves, no K split (p1B)"


def run():
    gemv = kb.load_dir(HERE / "n1024k")
    skw = kb.load_dir(HERE / "n1024k")
    skw._GEMV_M = ()
    skw._SKW_CONFIG[1] = skw._SKW_CONFIG[2] = (4, 4, 8)
    skw._launcher.cache_clear()
    ring = kb.load_dir(HERE / "p1B")
    points, notes = [], []
    for n in (1024, 896):
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": 7168}, workloads=[{"m": 1}, {"m": 2}]))
        for case in task.cases:
            m = int(case.split("=")[1])
            place = {"op": "gemm", "n": n, "k": 7168, "m": m}
            try:
                for name, mod in (("gemv", gemv), ("skw", skw), ("ring", ring)):
                    acc = kb.accuracy(task, mod.run, case)["out"]
                    notes.append(f"n={n} m={m} {name} snr {acc['snr_db']:.1f} dB")
                    assert acc["snr_db"] > 40, (n, m, name, acc)
                arms = {"gemv": gemv.run, "skw": skw.run, "ring": ring.run}
                if (n, m) == (1024, 1):
                    arms["gemv_again"] = gemv.run
                t = kb.time_kernels(task, case, arms)
            except Exception as error:  # noqa: BLE001
                notes.append(f"n={n} m={m} failed: {type(error).__name__}: {error}")
                continue
            points.append(kb.point(place, t["gemv"], t["skw"], labels=(GEMV, SKW), claim="a",
                                   original=n == 1024, line=1, evidence="E123 (small_m.md line 593)"))
            points.append(kb.point(place, t["ring"], t["gemv"], labels=(RING, GEMV),
                                   claim="a" if n == 896 else None, line=1))
            if (n, m) == (1024, 1):
                points.append(kb.point(place, t["gemv"], t["gemv_again"], labels=(GEMV, GEMV + " (again)"),
                                       control=True, line=1))
    return {"points": points, "notes": notes,
            "finding": "the book's GEMV against its skw(4,4,8) and p1B's ring at N 1024 and 896, m 1, 2"}

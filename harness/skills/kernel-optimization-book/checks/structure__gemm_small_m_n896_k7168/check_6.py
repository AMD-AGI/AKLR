"""Statement 2 away from N 896 x K 7168, order structure__gemm_small_m_n896_k7168:
"At m >= 8 p1A's structure is faster than p1B's (4.61 against 4.99 us at m 16, 2.5% at m 64, 2.3% at m 256)."
Both kernels' tables (tuned at N 896, K 7168) run unchanged at N 1792 (twice the tiles: 2 x 224 workgroups against 256
CUs) and K 14336 (twice the K steps per split, B 25.7 MB); p1B reads N and K from the tensors (copy beside this file).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "structure__gemm_small_m_n896_k7168", "page": "gemm/small_m.md", "statements": [2]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
A_LABEL = {16: "p1A: 16x32 tile, split 8, splits on one XCD, slots in L2",
           64: "p1A: 64x32 tile, split 8, splits on one XCD, slots in L2",
           256: "p1A: 64x64 tile, split 4, splits over XCDs, arrival counter"}
B_LABEL = {16: "p1B: 32x32 tile, split 8, device scope, every split reads partners",
           64: "p1B: 32x32 tile, split 4, device scope, every split reads partners",
           256: "p1B: 64x56 tile, split 4, device scope, every split reads partners"}


def run():
    p1a = kb.load_dir(HERE / "p1A")
    p1b = kb.load_dir(HERE / "p1B")
    points, notes = [], []
    for n, k in ((1792, 7168), (896, 14336)):
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in (16, 64, 256)]))
        for case in task.cases:
            m = int(case.split("=")[1])
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            try:
                for name, mod in (("p1A", p1a), ("p1B", p1b)):
                    acc = kb.accuracy(task, mod.run, case)["out"]
                    notes.append(f"{place} {name} snr {acc['snr_db']:.1f} dB")
                    assert acc["snr_db"] > 40, (place, name, acc)
                arms = {"p1A": p1a.run, "p1B": p1b.run}
                if (n, m) == (1792, 64):
                    arms["p1A_again"] = p1a.run
                t = kb.time_kernels(task, case, arms)
            except Exception as error:  # noqa: BLE001
                notes.append(f"{place} failed: {type(error).__name__}: {str(error)[:200]}")
                continue
            points.append(kb.point(place, t["p1A"], t["p1B"], labels=(A_LABEL[m], B_LABEL[m]), line=2))
            if "p1A_again" in t:
                points.append(kb.point(place, t["p1A"], t["p1A_again"], labels=(A_LABEL[m], A_LABEL[m] + " (again)"),
                                       control=True, line=2))
    return {"points": points, "notes": notes, "finding": "p1A against p1B at N 1792 and K 14336, m 16, 64, 256"}

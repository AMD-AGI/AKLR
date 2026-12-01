"""Structure at m <= 4 on a bf16 GEMM, order structure__gemm_small_m_n896_k7168, statement 1 (candidate text):

"At m <= 4 on N 896 x K 7168 a ring of four waves without K split (aiter's skinny structure, 4x4x128;
/shared/ab_kernels/p1B) is faster than a dot2 GEMV at m 1, 2 and a 16x16 tile at split 4 at m 4
(/shared/ab_kernels/p1A): 3.64 against 3.75 us at m 1, 4.02 against 4.31 us at m 4. The page (small_m.md, GEMV at
m 1, 2) says the opposite from N 1024: find the boundary in N and K."

Arms (copies of the two lanes' kernels, beside this file; p1B only reads N and K from the tensors):
  a = p1B: 4x4 tile, block_k 128, 4 waves split K inside the workgroup, LDS ring 8 deep, no K split, N/4 workgroups
  b = p1A: m 1: dot2 GEMV, 2 waves x 2 columns a workgroup (N/2 workgroups); m 2: 7 waves x 4 columns (N/4);
      m 4: 16x16 MFMA tile, K split 4 across workgroups on one XCD, fold in launch (N/16 x 4 workgroups)
Axes: N (ring workgroups N/4 against 256 CUs), K (bytes of B, K steps per workgroup).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "structure__gemm_small_m_n896_k7168", "page": "gemm/small_m.md", "statements": [1]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

# (n, k): ms
# p1A's GEMVs need K a multiple of 1024 (m 1) and 3584 (m 2), its m-4 tile K / 4 >= 14 x 64
PLACES = [
    ((896, 7168), (1, 2, 4)),
    ((1024, 7168), (1, 4)),
    ((2048, 7168), (1, 4)),
    ((512, 7168), (1,)),
    ((896, 14336), (1, 4)),
    ((896, 2048), (1,)),
]
LABEL_B = {1: "dot2 GEMV, 2 waves x 2 columns", 2: "dot2 GEMV, 7 waves x 4 columns",
           4: "16x16 tile, split-K 4 on one XCD, fold in launch"}
RING = "ring 4x4x128, 4 waves, no K split"


def run():
    ring = kb.load_dir(HERE / "p1B")
    other = kb.load_dir(HERE / "p1A")
    points, notes = [], []
    for (n, k), ms in PLACES:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            try:
                measure(task, case, n, k, m, ring, other, points, notes)
            except Exception as error:  # noqa: BLE001 - a place that cannot run is reported, the others still count
                notes.append(f"n={n} k={k} m={m} failed: {type(error).__name__}: {error}")
    return {"points": points, "notes": notes,
            "finding": "ring without K split against p1A's GEMV (m 1, 2) / split-4 16x16 tile (m 4) across N and K"}


def measure(task, case, n, k, m, ring, other, points, notes):
        snr = {}
        for label, kern in (("ring", ring), ("p1A", other)):
            acc = kb.accuracy(task, kern.run, case)["out"]
            snr[label] = round(acc["snr_db"], 1)
            assert acc["snr_db"] > 40, (n, k, m, label, acc)
        notes.append(f"n={n} k={k} m={m} snr {snr}")
        arms = {"ring": ring.run, "p1A": other.run}
        control = (n, k, m) == (896, 7168, 1)
        if control:
            arms["ring_again"] = ring.run
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        points.append(kb.point(place, t["ring"], t["p1A"], labels=(RING, LABEL_B[m]),
                               claim="a" if (n, k) == (896, 7168) else None,
                               original=(n, k) == (896, 7168), line=1))
        if control:
            points.append(kb.point(place, t["ring"], t["ring_again"], labels=(RING, RING + " (again)"),
                                   control=True, line=1))

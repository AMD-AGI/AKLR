"""gemm/workflow.md line 68 (Step 1 — establish that it really is a GEMM), unmarked, no evidence:
"- Which data is re-read often enough that staging it through LDS pays for itself?"

The question implies a relation an author acts on: operands with little re-use are better loaded straight to
VGPRs, and LDS staging pays once data is re-read enough. Measured here on two operand paths built from the same
kernel (ab_kernels/p1A's builders, copied under lds_vs_direct/): a direct-to-VGPR dot2 GEMV (K split across the
waves of a workgroup, no operand in LDS) against an LDS DMA ring feeding MFMA 16x16 (K split across 4 waves of a
workgroup). m sets how many rows re-use each B element (and the MFMA 16-row tile's fill); n, k change the grid,
K steps per wave and bytes of B (12.8 MB and 8 MB, both past the 4 MiB L2; read from HBM on this ruler).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__workflow__02_step_1_establish_that_it_really_is_a_gem", "page": "gemm/workflow.md",
        "statements": [68]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SHAPES = {(896, 7168): (1, 4, 8, 16, 32), (4096, 1024): (1, 4, 8, 16, 32)}


def run():
    direct = kb.load_dir(HERE / "lds_vs_direct", "direct.py")
    lds = kb.load_dir(HERE / "lds_vs_direct", "lds.py")
    points, notes = [], []
    for (n, k), ms in SHAPES.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            for label, kr in (("direct", direct), ("lds", lds)):
                acc = kb.accuracy(task, kr.run, case)["out"]["snr_db"]
                assert acc > 40, (case, label, acc)
            arms = {"direct-to-VGPR dot2 GEMV": direct.run, "LDS DMA ring + MFMA": lds.run}
            control = (n, k, m) == (896, 7168, 1)
            if control:
                arms["direct-to-VGPR dot2 GEMV (again)"] = direct.run
            t = kb.time_kernels(task, case, arms, baseline=False)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            # the reading of the question: at little re-use (small m) the direct path wins
            points.append(kb.point(place, t["direct-to-VGPR dot2 GEMV"], t["LDS DMA ring + MFMA"],
                                   labels=("direct-to-VGPR dot2 GEMV", "LDS DMA ring + MFMA"),
                                   claim="a" if m <= 4 else "b", original=False, line=68))
            if control:
                points.append(kb.point(place, t["direct-to-VGPR dot2 GEMV"], t["direct-to-VGPR dot2 GEMV (again)"],
                                       labels=("direct-to-VGPR dot2 GEMV", "same, again"), control=True, line=68))
    return {"points": points,
            "finding": "direct-to-VGPR GEMV against LDS-staged MFMA ring, same K split, across m and two (n, k)"}

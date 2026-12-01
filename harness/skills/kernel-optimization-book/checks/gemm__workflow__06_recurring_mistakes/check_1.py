"""gemm/workflow.md, "Recurring mistakes", line 157 (unmarked, no evidence id):
  "- Benchmarking one shape and tuning until it wins."

The relation the line asserts: a configuration tuned until it wins at one shape is not, in general, the winner
at a neighbouring shape. Tested on the delivered FlyDSL BF16 GEMM n=1024 k=7168 (339a1e8f35d37e20), whose builder
keeps a per-M configuration table (_SKW_CONFIG). Two arms, each pinning ONE row of that table for every shape:
  a = the row tuned for m=16:  W=4 waves split K, TM=16 x TN=8 tile, M-block 8 rows, 6-slot LDS ring, K rotation 1
  b = the row tuned for m=128: W=4 waves split K, TM=32 x TN=16 tile, 4-slot LDS ring, K rotation 27
Axes: m (tiles per CU: arm a launches 2.0x..32x the tiles of arm b), n (tile count against 256 CUs), k (K steps
per wave: J = k/256 lines). Places: n=1024 k=7168 at m=16,32,64,128,256; n=4096 k=7168 at m=16,128;
n=1024 k=2048 at m=16,128.
"""
import os
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__workflow__06_recurring_mistakes", "page": "gemm/workflow.md", "statements": [157]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = ("split-K W4, tile 16x8 M-block 8, ring 6 (table row m=16)",
          "split-K W4, tile 32x16, ring 4, rot 27 (table row m=128)")
GRID = [(1024, 7168, (16, 32, 64, 128, 256)), (4096, 7168, (16, 128)), (1024, 2048, (16, 128))]


def run():
    a = kb.load_dir(os.path.join(HERE, "cfg_m16"))
    b = kb.load_dir(os.path.join(HERE, "cfg_m128"))
    points = []
    for n, k, ms in GRID:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(case.split("=")[1])
            for kern in (a, b):
                acc = kb.accuracy(task, kern.run, case)["out"]
                assert acc["snr_db"] > 40 and acc["nonfinite_match"], (case, acc)
            control = (n, k, m) == (1024, 7168, 16)
            arms = {"a": a.run, "b": b.run}
            if control:
                arms["a_again"] = a.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            claim = "a" if m == 16 and (n, k) == (1024, 7168) else ("b" if m == 128 and (n, k) == (1024, 7168) else None)
            points.append(kb.point(place, t["a"], t["b"], labels=LABELS, claim=claim,
                                   original=(n, k) == (1024, 7168) and m in (16, 128), line=157))
            if control:
                points.append(kb.point(place, t["a"], t["a_again"], labels=(LABELS[0], LABELS[0] + " (again)"),
                                       control=True, line=157))
    return {"points": points,
            "finding": "per-place winner between the m=16-tuned and m=128-tuned rows of one builder's table"}

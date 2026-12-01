import sys; sys.path.insert(0, "/exp")
import kbcheck as kb, os
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
H = os.path.dirname(os.path.abspath(__file__))
ms = [int(x) for x in sys.argv[1].split(",")]
task = kb.Task(kb.schema_text(GEMM, axes={"n": 3072, "k": 1024}, workloads=[{"m": m} for m in ms]))
ks = {n: kb.load_dir(f"{H}/{n}") for n in sys.argv[2].split(",")}
for case in task.cases:
    for l, k in ks.items():
        print(case, l, kb.accuracy(task, k.run, case), flush=True)
    t = kb.time_kernels(task, case, {l: k.run for l, k in ks.items()}, rounds=6)
    for l, v in t.items():
        print(case, l, kb.summary(v), flush=True)

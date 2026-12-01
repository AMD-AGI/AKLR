import sys, itertools; sys.path.insert(0, "/exp")
import kbcheck as kb
D = sys.argv[1]; shapes = [tuple(map(int, s.split(","))) for s in sys.argv[2:]]
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
def cfg(W, TN, k, TM=16):
    LB = TM*128 + max(1, TN//8)*1024
    R = min(6, 160*1024 // (W*LB), k//W//64)
    return (W, TN, R, TM, None, 1)
for m, n, k in shapes:
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    case = task.cases[0]
    arms = {}
    for W, TN in itertools.product((2, 4, 8), (4, 8, 16)):
        mod = kb.load_dir(D + "/skw"); mod.CFG = cfg(W, TN, k, 32 if m >= 128 else 16)
        acc = kb.accuracy(task, mod.run, case)
        print(m, n, k, W, TN, mod.CFG, acc, flush=True)
        arms[f"W{W}TN{TN}"] = mod.run
    t = kb.time_kernels(task, case, arms, baseline=True, rounds=8)
    for l, v in sorted(t.items(), key=lambda x: sorted(x[1])[len(x[1])//2]):
        print(case, n, k, l, round(sorted(v)[len(v)//2], 2), flush=True)

"""ISA of the loop barriers of the n6144_k1536 skinny GEMM arms (book flydsl/gemm.md line 258, E8): for each
s_barrier of the kernel, the s_waitcnt lines directly before it. Usage: isa_probe.py <arm folder> <m> [k]
(set FLYDSL_DEBUG_DUMP_ASM=1 FLYDSL_DUMP_DIR=<dir> FLYDSL_RUNTIME_ENABLE_CACHE=0; prints the summary)."""
import sys, os, glob, re; sys.path.insert(0, "/exp")
import kbcheck as kb
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k1536/2ad128ac8ad9facc.json"
arm, m = sys.argv[1], int(sys.argv[2]); k = int(sys.argv[3]) if len(sys.argv) > 3 else 1536
task = kb.Task(kb.schema_text(T, axes={"n": 6144, "k": k}, workloads=[{"m": m}]))
kb.accuracy(task, kb.load_dir(arm).run, task.cases[0])
isa = open(glob.glob(os.environ["FLYDSL_DUMP_DIR"] + "/gemm*/*final_isa.s")[0]).read().splitlines()
code = [l.strip() for l in isa if l.strip() and not l.strip().startswith((";", "."))]
for i, l in enumerate(code):
    if l.startswith("s_barrier"):
        before = [c for c in code[max(0, i - 6):i] if c.startswith("s_waitcnt")]
        print("BARRIER", i, "waits before:", before)

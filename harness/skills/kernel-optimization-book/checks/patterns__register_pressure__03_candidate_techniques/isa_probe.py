"""python3 isa_probe.py <cap> <m>...: compile cap_<cap> at each m (cache off), print VGPR/AGPR/spill counts of
gemm_lds_kernel from the final ISA and the accuracy against the baseline."""
import os, sys, tempfile, re, glob
dump = tempfile.mkdtemp()
os.environ.update(FLYDSL_RUNTIME_ENABLE_CACHE="0", FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=dump)
sys.path.insert(0, "/exp"); import kbcheck as kb
from pathlib import Path
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k4096/8558eb8e9b001462.json"
cap, ms = sys.argv[1], [int(x) for x in sys.argv[2:]]
task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in ms]))
k = kb.load_dir(HERE / f"cap_{cap}")
for case in task.cases:
    before = set(glob.glob(f"{dump}/**/*.s", recursive=True))
    acc = kb.accuracy(task, k.run, case)
    for f in sorted(set(glob.glob(f"{dump}/**/*.s", recursive=True)) - before):
        t = open(f).read()
        if "gemm_lds_kernel" not in f and "/gemm_kernel" not in f: continue
        print(Path(f).parent.name, end=" ")
        g = lambda key: (re.findall(rf"\.{key}:?\s+(\d+)", t) or ["?"])[0]
        print(f"cap={cap} {case} vgpr={g('vgpr_count')} accum_offset={g('amdhsa_accum_offset')} "
              f"next_free_vgpr={g('amdhsa_next_free_vgpr')} spill={g('vgpr_spill_count')} "
              f"scratch_ops={len(re.findall(r'scratch_(load|store)', t))} acc={acc}")

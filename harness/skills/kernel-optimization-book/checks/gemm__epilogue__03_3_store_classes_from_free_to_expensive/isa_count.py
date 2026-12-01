"""Compile one arm of the N=7168 K=1536 GEMM at one m with FlyDSL's final-ISA dump and print instruction counts as
JSON. Used by check_8 in a subprocess (the dump is switched on by environment before FlyDSL is imported)."""
import json, os, sys, tempfile
arm, m = sys.argv[1], int(sys.argv[2])
dump = tempfile.mkdtemp(prefix="isa_")
os.environ.update(FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=dump, FLYDSL_RUNTIME_ENABLE_CACHE="0")
sys.path.insert(0, "/exp")
import kbcheck as kb
HERE = os.path.dirname(os.path.abspath(__file__))
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n7168_k1536/f3ec187fc9c5a36c.json"
task = kb.Task(kb.schema_text(T, workloads=[{"m": m}]))
k = kb.load_impl(T) if arm == "delivered" else kb.load_dir(os.path.join(HERE, arm))
acc = kb.accuracy(task, k.run, task.cases[0])["out"]["snr_db"]
counts = {}
for root, _, files in os.walk(dump):
    for f in files:
        if f.endswith("final_isa.s"):
            lines = [l.strip() for l in open(os.path.join(root, f)) if l.startswith("\t") and not l.strip().startswith((";", "."))]
            for p in ("v_permlane16_swap", "s_nop", "ds_write_b16", "ds_write2_b64", "buffer_store_dwordx4",
                      "buffer_store_dwordx2", "v_cvt_pk_bf16_f32"):
                counts[p] = counts.get(p, 0) + sum(1 for l in lines if l.startswith(p))
print("ISA_COUNTS " + json.dumps({"snr_db": acc, **counts}))

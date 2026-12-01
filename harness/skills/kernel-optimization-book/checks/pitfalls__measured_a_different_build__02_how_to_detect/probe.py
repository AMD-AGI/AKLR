"""One compile-and-run of the delivered gemm_n1024_k7168 kernel (or a folder copy) in a fresh process: what the
FlyDSL disk cache and the IR dump hold afterwards. Not a timing: it prints JSON for check_1.py."""
import json, os, sys, time
sys.path.insert(0, "/exp")
import kbcheck as kb

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
cache, dump, src, ms = sys.argv[1], sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4].split(",")]
import flydsl
task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in ms]))
kernel = kb.load_impl(TEMPLATE) if src == "delivered" else kb.load_dir(src)
out = {"flydsl": flydsl.__version__, "flydsl_file": flydsl.__file__, "dump_ir": os.environ.get("FLYDSL_DUMP_IR", ""),
       "cases": {}}
for case in task.cases:
    t0 = time.perf_counter()
    acc = kb.accuracy(task, kernel.run, case)["out"]
    out["cases"][case] = {"first_call_s": time.perf_counter() - t0, "snr_db": acc.get("snr_db"),
                          "max_abs_diff": acc.get("max_abs_diff")}
pkl = sorted(str(p.relative_to(cache)) for p in __import__("pathlib").Path(cache).rglob("*.pkl"))
out["pkl"] = pkl
names = {}
if dump and os.path.isdir(dump):
    for root, _, files in os.walk(dump):
        for f in files:
            if f.endswith("final_isa.s"):
                text = open(os.path.join(root, f)).read()
                ks = [l.split()[1] for l in text.splitlines() if l.strip().startswith(".amdhsa_kernel ")]
                vg = [l.split()[1] for l in text.splitlines() if ".amdhsa_next_free_vgpr" in l]
                names[os.path.relpath(os.path.join(root, f), dump)] = {"kernels": ks, "next_free_vgpr": vg}
out["isa"] = names
print("PROBE" + json.dumps(out, default=str))

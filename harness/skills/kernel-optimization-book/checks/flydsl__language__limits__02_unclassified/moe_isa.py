"""Compile one SiTUv2 fused-MoE arm at the first case of its schema with FlyDSL's dumps on, and print
"MOEISA {json}": per stage-1 kernel, ds_read2_b32 / ds_read2_b64 / ds_read_b128 counts and the ISA hash, and the
output's accuracy. Usage: moe_isa.py <delivered json> <arm: delivered | folder> <dumpdir>"""
import glob, hashlib, json, os, sys
os.environ["FLYDSL_DUMP_IR"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = sys.argv[3]
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402
T, arm, dump = sys.argv[1:4]
task = kb.Task.of_file(T)
k = kb.load_impl(T) if arm == "delivered" else kb.load_dir(arm)
case = task.cases[0]
acc = kb.accuracy(task, k.run, case)
out = {"case": case, "snr_db": acc["out"]["snr_db"], "kernels": {}}
for d in sorted(glob.glob(os.path.join(dump, "mfma_moe1*"))):
    isa = glob.glob(os.path.join(d, "*final_isa.s"))
    s = open(isa[0]).read()
    out["kernels"][os.path.basename(d)] = {
        "ds_read2_b32": s.count("ds_read2_b32"), "ds_read2_b64": s.count("ds_read2_b64"),
        "ds_read_b128": s.count("ds_read_b128"), "sha": hashlib.sha256(s.encode()).hexdigest()[:16]}
print("MOEISA " + json.dumps(out))

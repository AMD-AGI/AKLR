"""Compile one arm (a folder under arms/) with FlyDSL's ISA dump on, run it once on the n_q case given, and print
JSON: the accuracy against the baseline and the short-sequence kernel's final ISA statistics. Run in its own process
(the dump switch is read at compile time): python3 isa_dump.py <arm folder> <n_q>"""
import sys, os, json, re, tempfile, hashlib
from pathlib import Path

arm, n_q = Path(sys.argv[1]).resolve(), int(sys.argv[2])
dump = tempfile.mkdtemp(prefix="isa_")
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = dump
os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
sys.path.insert(0, "/exp")
import kbcheck as kb

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json"
task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_q": n_q, "n_kv": n_q, "n_offsets": 2}]))
k = kb.load_dir(arm)
acc = kb.accuracy(task, k.run, task.cases[0])

files = [p for p in Path(dump).rglob("*") if p.is_file() and p.suffix in (".s", ".asm", ".isa")]
files = [p for p in files if "short_causal_attn" in p.read_text(errors="ignore")] or files
text = max((p.read_text(errors="ignore") for p in files), key=len) if files else ""
body = []
for line in text.splitlines():
    s = line.split(";")[0].strip()
    if not s or s.startswith(".") or s.endswith(":"):
        continue
    body.append(s)
norm = [re.sub(r"\b[vsa]\[?\d+(:\d+)?\]?", "R", s) for s in body]
ops = [s.split()[0] for s in body]
# longest run of v_exp with no MFMA between (VALU allowed between)
run = best = 0
for o in ops:
    if o.startswith("v_exp"):
        run += 1; best = max(best, run)
    elif "mfma" in o:
        run = 0
# per basic block: the loop body's blocks are the ones with MFMAs
blocks, cur = [], {"label": "entry", "ops": []}
for line in text.splitlines():
    t = line.split(";")[0].strip()
    if re.match(r"^\.LBB\d+_\d+:", t):
        blocks.append(cur); cur = {"label": t[:-1], "ops": []}
    elif t and not t.startswith(".") and not t.endswith(":"):
        cur["ops"].append(t)
blocks.append(cur)
def stats(b):
    o = [x.split()[0] for x in b["ops"]]
    r = m = 0
    for x in o:
        if x.startswith("v_exp"): r += 1; m = max(m, r)
        elif "mfma" in x: r = 0
    return [b["label"], sum("mfma" in x for x in o), sum(x.startswith("v_exp") for x in o), sum(x.startswith("ds_read") for x in o),
            m, sum("lgkmcnt(0)" in x for x in b["ops"])]
per_block = [stats(b) for b in blocks if any("mfma" in x for x in b["ops"])]
vg = re.search(r"\.vgpr_count:\s+(\d+)", text)
print(json.dumps({
    "arm": arm.name, "n_q": n_q, "accuracy": acc, "files": len(files),
    "sha_exact": hashlib.sha1("\n".join(body).encode()).hexdigest()[:12],
    "sha_regnorm": hashlib.sha1("\n".join(norm).encode()).hexdigest()[:12],
    "sha_opcodes": hashlib.sha1("\n".join(ops).encode()).hexdigest()[:12],
    "n_inst": len(ops), "mfma": sum("mfma" in o for o in ops), "exp": sum(o.startswith("v_exp") for o in ops),
    "lgkmcnt0": sum(("lgkmcnt(0)" in s) for s in body), "s_nop": sum(o == "s_nop" for o in ops),
    "max_bare_exp_run": best, "vgpr": int(vg.group(1)) if vg else None,
    "blocks[label,mfma,exp,ds_read,max_bare_exp_run,lgkmcnt0]": per_block,
}, default=str))

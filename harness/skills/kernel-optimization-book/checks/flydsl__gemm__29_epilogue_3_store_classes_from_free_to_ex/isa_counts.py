"""Compile one kernel with FlyDSL's ISA dump on and print the store-related instruction counts as JSON.

    python3 isa_counts.py probe <variant>          the minimal probe in hi_store/kernel.py
    python3 isa_counts.py impl <impl.json> <m>     a delivered GEMM at n, k of its schema and the given m

Run in a fresh process (the dump settings are read when FlyDSL compiles); it launches each kernel once, untimed.
"""
import glob, json, os, re, sys, tempfile

dump = tempfile.mkdtemp(prefix="kb_isa_")
os.environ["FLYDSL_DEBUG_DUMP_ASM"] = "1"
os.environ["FLYDSL_DUMP_DIR"] = dump
os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = tempfile.mkdtemp(prefix="kb_fly_")  # a cached build skips the dump
os.environ.setdefault("KBCHECK_NO_TRACER", "1")
sys.path.insert(0, "/exp")
import torch  # noqa: E402

here = os.path.dirname(os.path.abspath(__file__))
if sys.argv[1] == "probe":
    sys.path.insert(0, os.path.join(here, "hi_store"))
    import kernel as K  # noqa: E402
    x = torch.randn(2 * 4096, device="cuda")
    out = K.run(x, int(sys.argv[2]))
    torch.cuda.synchronize()
    ok = torch.equal(out, torch.cat([x[0::2], x[1::2]]).to(torch.bfloat16))
else:
    import kbcheck as kb  # noqa: E402
    template, m = sys.argv[2], int(sys.argv[3])
    import json as _j
    axes = _j.load(open(template))["axes"]
    task = kb.Task(kb.schema_text(template, workloads=[{"m": m}]))
    kernel = kb.load_impl(template)
    case = task.cases[0]
    ok = kb.accuracy(task, kernel.run, case)
    torch.cuda.synchronize()

text = ""
KEEP = os.environ.get("KB_ISA_KEEP")
for path in glob.glob(os.path.join(dump, "**", "*final_isa.s"), recursive=True):
    text += open(path).read()
if KEEP: open(KEEP, "w").write(text)
lines = [l.strip() for l in text.splitlines() if l.strip() and not l.strip().startswith((";", "."))]
count = lambda pat: sum(1 for l in lines if re.match(pat, l))
print(json.dumps({
    "ok": ok if isinstance(ok, bool) else str(ok),
    "isa_files": len(glob.glob(os.path.join(dump, "**", "*final_isa.s"), recursive=True)),
    "buffer_store_short": count(r"buffer_store_short\s"),
    "buffer_store_short_d16_hi": count(r"buffer_store_short_d16_hi"),
    "global_store_short": count(r"global_store_short\s"),
    "global_store_short_d16_hi": count(r"global_store_short_d16_hi"),
    "buffer_store_dword": count(r"buffer_store_dword"),
    "v_lshrrev_b32_16": count(r"v_lshrrev_b32\S*\s+v\d+,\s*16,"),
    "v_cvt_pk_bf16_f32": count(r"v_cvt_pk_bf16_f32"),
}))

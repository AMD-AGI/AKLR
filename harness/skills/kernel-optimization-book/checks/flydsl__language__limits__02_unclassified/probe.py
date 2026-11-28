"""Compile one kern.py variant and report what the dumps hold. Usage: probe.py <variant> <dumpdir> [gpu]
Prints one line "PROBE {json}". Environment from the caller (COMPILE_ONLY/ARCH for compile-only, FLYDSL_* flags).
With 'gpu' it also launches: bar_* 200 times (count launches where wave 0 read a stale word), ldsbytes* once."""
import glob, json, os, re, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
variant, dump = sys.argv[1], sys.argv[2]
gpu_run = len(sys.argv) > 3 and sys.argv[3] == "gpu"
os.environ.setdefault("FLYDSL_DUMP_DIR", dump)
import torch  # noqa: E402
import kern  # noqa: E402

out = {"variant": variant}
try:
    launch, args = kern.build(variant, "cuda" if gpu_run else "cpu")
    launch(*args)
    out["compiled"] = True
    if gpu_run:
        try:
            torch.cuda.synchronize()
            out["first_call_error"] = None
        except Exception as e:  # noqa: BLE001
            out["first_call_error"] = f"{type(e).__name__}: {str(e)[:160]}"

except Exception as e:  # noqa: BLE001
    out["compiled"] = False
    out["error"] = f"{type(e).__name__}: {str(e)[:300]}"

if gpu_run and out.get("compiled") and (out.get("first_call_error") is None or variant.startswith("ldsbytes")):
    x, y, _ = args
    if variant.startswith("bar_"):
        stale = 0
        launches = 200
        for i in range(launches):
            y.fill_(-1.0)
            launch(x, y, 1000 * (i + 1))
            torch.cuda.synchronize()
            want = (torch.arange(64, device="cuda") + 1000 * (i + 1)).float()
            got0 = y.view(-1, 4)[:64, 0]   # wave 0's lanes
            got1 = y.view(-1, 4)[64:128, 0]
            if not torch.equal(got0, want) or not torch.equal(got1, want):
                stale += 1
        out["launches"] = launches
        out["stale_launches"] = stale
    elif variant.startswith("denorm_"):
        xd = torch.full_like(x, 1.0e-39)          # an f32 denormal; the kernel writes 2 * x
        y.fill_(-1.0)
        launch(xd, y, 0)
        torch.cuda.synchronize()
        out["denormal_out_nonzero"] = int((y[:256] != 0).sum().item())
        out["denormal_out_value"] = float(y[0].item())
    elif variant.startswith("ldsbytes"):
        # y was zeros before the first launch (kern._io); the kernel writes 7..70 into its first 64 rows
        want = ((torch.arange(64) + 1) % 64 + 7).float()
        try:
            out["written"] = int((y.cpu().view(-1, 4)[:64, 0] == want).sum().item())
        except Exception as e:  # noqa: BLE001
            out["written"] = None
            out["read_back_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        try:
            torch.ones(4, device="cuda").add_(1.0)       # the next torch kernel launch
            out["next_torch_kernel_error"] = None
        except Exception as e:  # noqa: BLE001
            out["next_torch_kernel_error"] = f"{type(e).__name__}: {str(e)[:120]}"

files = sorted(glob.glob(os.path.join(dump, "*", "*")))
out["files"] = [os.path.relpath(f, dump) for f in files]
isa = [f for f in files if f.endswith("final_isa.s")]
ll = [f for f in files if f.endswith("llvm_ir.ll")]
if isa:
    s = open(isa[-1]).read()
    code = [l.strip() for l in s.splitlines() if l.strip() and not l.strip().startswith((";", ".", "//"))]
    ops = {}
    for l in code:
        m = re.match(r"([a-z_0-9]+)\s", l + " ")
        if m:
            ops[m.group(1)] = ops.get(m.group(1), 0) + 1
    out["ops"] = ops
    for key in ("vgpr_count", "vgpr_spill_count", "agpr_count", "sgpr_spill_count", "group_segment_fixed_size",
                "private_segment_fixed_size"):
        m = re.search(r"\." + key + r":\s+(\d+)", s)
        out[key] = int(m.group(1)) if m else None
    m = re.search(r"\.amdhsa_float_denorm_mode_32\s+(\d+)", s)
    out["float_denorm_mode_32"] = int(m.group(1)) if m else None
    out["isa_sha"] = __import__("hashlib").sha256(s.encode()).hexdigest()[:16]
if ll:
    t = open(ll[-1]).read()
    out["ll_sha"] = __import__("hashlib").sha256(t.encode()).hexdigest()[:16]
    out["ll_attrs"] = [l for l in t.splitlines() if l.startswith("attributes #0")]
    out["ll_probe_attr"] = t.count("kbcheck-probe")
    out["ll_wpe"] = re.findall(r'"amdgpu-waves-per-eu"="([^"]*)"', t)
    out["ll_denorm"] = re.findall(r'"denormal-fp-math-f32"="([^"]*)"', t)
stages = {}
for f in files:
    if f.endswith(".mlir"):
        txt = open(f).read()
        stages[os.path.basename(f)] = {"gpu_barrier": txt.count("gpu.barrier"), "probe": txt.count("kbcheck-probe"),
                                        "passthrough_key": len(re.findall(r'\bpassthrough\s*=', txt))}
out["stages"] = stages
print("PROBE " + json.dumps(out))

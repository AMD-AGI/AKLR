"""python3 isa_probe.py <mode>: compile dma_probe in this fresh process with FlyDSL's ASM dump, run it once, and
print one line "ISA {json}": the LDS-DMA instructions of the final ISA with their cache modifiers, and whether
the bytes landed (out == src)."""
import glob, json, os, re, sys, tempfile
d = tempfile.mkdtemp()
os.environ.update(FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
import dma_probe as dp  # noqa: E402
mode = sys.argv[1]
call = dp.build(mode)
n = 64 * dp.nbytes_of(mode)
src = torch.randint(0, 256, (n,), dtype=torch.uint8, device="cuda")
out = torch.zeros(n, dtype=torch.uint8, device="cuda")
call(src, out)
torch.cuda.synchronize()
isa = open(glob.glob(d + "/probe*/*final_isa.s")[0]).read().splitlines()
dma = [l.strip() for l in isa if re.match(r"\s*(buffer_load|global_load)\S*\s.*\blds\b", l)
       or re.match(r"\s*global_load_lds", l)]
mods = []
for l in dma:
    m = [t for t in ("sc0", "sc1", "nt") if re.search(r"\b%s\b" % t, l)]
    mods.append(m)
print("ISA " + json.dumps({"mode": mode, "dma": dma, "mods": mods, "landed": bool(torch.equal(src, out))}))

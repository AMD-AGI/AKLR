"""ISA of div_kernel's arms: python3 isa_probe.py <arm> <waves> [split] -> one line "ISA {json}": the number of
s_barrier in the final ISA, and for each the branch/exec instructions in the 6 lines before it. Compiles in a fresh
process with FlyDSL's ASM dump into a temp dir (GPU: a compile only, no launch)."""
import json, os, sys, tempfile, glob
d = tempfile.mkdtemp()
os.environ.update(FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import div_kernel as dk  # noqa: E402
arm, waves = sys.argv[1], int(sys.argv[2])
split = int(sys.argv[3]) if len(sys.argv) > 3 else 32
dk.build(arm, waves, 8, split)
isa = open(glob.glob(d + "/div*/*final_isa.s")[0]).read().splitlines()
code = [l.strip() for l in isa if l.strip() and not l.strip().startswith((";", ".", "//"))]
bars = [i for i, l in enumerate(code) if l.startswith("s_barrier")]
ctx = [[c for c in code[max(0, i - 6):i] if c.startswith(("s_cbranch", "s_and_saveexec", "s_and_b64 exec", "s_mov_b64 exec")) or c.endswith(":")] for i in bars]
print("ISA " + json.dumps({"arm": arm, "n_barrier": len(bars), "context": ctx,
                           "execz_guard": any("s_cbranch_execz" in c for x in ctx for c in x)}))

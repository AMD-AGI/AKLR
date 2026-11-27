"""ISA of race_kernel's syncs: python3 isa_probe.py <sync> <vgpr 0|1> <waves> [asm_dma 0|1] -> one line "ISA {json}": for each
s_barrier of the final ISA, the s_waitcnt lines between the previous memory/barrier instruction and it, and whether
a buffer_load ... lds sits before it. Compiles in a fresh process with FlyDSL's ASM dump into a temp dir."""
import json, os, sys, tempfile, glob
d = tempfile.mkdtemp()
os.environ.update(FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import race_kernel as rk  # noqa: E402
sync, vgpr, waves = sys.argv[1], sys.argv[2] == "1", int(sys.argv[3])
asm = len(sys.argv) > 4 and sys.argv[4] == "1"
rk.build(sync, waves, 8, vgpr, asm)
isa = open(glob.glob(d + "/race*/*final_isa.s")[0]).read().splitlines()
code = [l.strip() for l in isa if l.strip() and not l.strip().startswith((";", ".", "//")) and not l.strip().endswith(":")]
bars = []
for i, l in enumerate(code):
    if l.startswith("s_barrier"):
        j, waits = i - 1, []
        while j >= 0 and not code[j].startswith(("buffer_", "ds_", "s_barrier", "global_")):
            if code[j].startswith("s_waitcnt"):
                waits.insert(0, code[j])
            j -= 1
        bars.append({"waits_before": waits, "dma_before": any(" lds" in c and "buffer_load" in c for c in code[:i]),
                     "prev_mem": code[j] if j >= 0 else ""})
print("ISA " + json.dumps({"sync": sync, "vgpr": vgpr, "barriers": bars}))

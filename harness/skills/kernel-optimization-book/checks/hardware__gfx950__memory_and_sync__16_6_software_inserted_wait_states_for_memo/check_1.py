"""hardware/gfx950/memory_and_sync.md §6 "Software-inserted wait states for memory, M0, EXEC and VCC" (no evidence ids;
the rows quote CDNA4 ISA ch04 §4.5 Table 11):
  l.254 "The hardware does not check for the following dependencies; they must be resolved by inserting NOPs or
         independent instructions."
  l.259 FLAT/global/BUFFER store x3/x4 -> "Write VGPRs holding writedata" 1 (l.260: VALU writes them: 2);
        note "BUFFER_STORE_* operations that use an SGPR for "offset" do not require any wait states."
  l.261 "VALU writes SGPR | VMEM reads that SGPR | 5"
Not a timing: a correctness probe. probe.hip runs each first/second pair in inline asm (the compiler's hazard
recognizer does not look inside an asm block) with 0..5 wait states (s_nop) between, over 2048x256 lanes x 20
launches, and counts lanes that saw the stale value. compiler_probe.hip shows what hipcc inserts on its own."""
import os, re, subprocess, sys, tempfile
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "hardware__gfx950__memory_and_sync__16_6_software_inserted_wait_states_for_memo",
        "page": "hardware/gfx950/memory_and_sync.md", "statements": [254, 259, 261]}
HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = 3
LINES = {"sgpr_vmem": 261, "global_store_x4_valu_overwrite": 259, "buffer_store_x4_imm_soffset_valu_overwrite": 259,
         "buffer_store_x4_sgpr_soffset_valu_overwrite": 259, "buffer_store_x4_sgpr_soffset_overwrite_other_vgpr": 259}
REQUIRED = {"sgpr_vmem": 5, "global_store_x4_valu_overwrite": 2, "buffer_store_x4_imm_soffset_valu_overwrite": 2,
            "buffer_store_x4_sgpr_soffset_valu_overwrite": 0}


def run():
    tmp = tempfile.mkdtemp(prefix="kbhazard_")
    exe = os.path.join(tmp, "probe")
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", os.path.join(HERE, "probe.hip"), "-o", exe], check=True)
    asm = os.path.join(tmp, "cp.s")
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "--cuda-device-only", "-S",
                    os.path.join(HERE, "compiler_probe.hip"), "-o", asm], check=True, stderr=subprocess.DEVNULL)
    text = open(asm).read()
    m = re.search(r"v_readfirstlane_b32 (s\d+), v\d+\n((?:\s*s_nop \d+\n)*)\s*buffer_load_dword [^\n]*\1 offen", text)
    compiler_ws = sum(int(n) + 1 for n in re.findall(r"s_nop (\d+)", m.group(2))) if m else -1
    kb.take_gpu()
    fractions = {}
    for _ in range(RUNS):
        with kb.quiet(timeout=60):
            out = subprocess.run([exe, "20"], check=True, capture_output=True, text=True).stdout
        for name, n, bad, lanes in re.findall(r"(\S+) nops=(\d+) bad=(\d+) lanes=(\d+)", out):
            fractions.setdefault((name, int(n)), []).append(int(bad) / int(lanes))
    points = []
    for (name, n), fr in sorted(fractions.items()):
        req = REQUIRED.get(name)
        points.append(kb.value({"op": "isa_hazard", "pair": name, "wait_states": n}, fr,
                               what="fraction of lanes that read/stored the stale value", unit="fraction",
                               line=LINES[name], control=(name.endswith("other_vgpr")),
                               manual_requires=req, original=(req is not None and n in (0, req))))
    points.append(kb.value({"op": "isa_hazard", "pair": "compiler_readfirstlane_soffset"}, [float(compiler_ws)],
                           what="wait states hipcc inserts between v_readfirstlane and the buffer_load using it",
                           unit="count", claimed=5.0, line=261))
    def f(name, n):
        v = fractions.get((name, n), [float("nan")])
        return sum(v) / len(v)
    finding = (f"VALU->SGPR->VMEM soffset: stale at {f('sgpr_vmem', 0):.3f}/{f('sgpr_vmem', 3):.3f}/"
               f"{f('sgpr_vmem', 4):.3g} with 0/3/4 wait states (manual 5; hipcc inserts {compiler_ws}); "
               f"x4 store data overwritten by VALU: {f('global_store_x4_valu_overwrite', 0):.3f}/"
               f"{f('global_store_x4_valu_overwrite', 1):.2g}/{f('global_store_x4_valu_overwrite', 2):.2g} at 0/1/2; "
               f"buffer store with SGPR soffset: {f('buffer_store_x4_sgpr_soffset_valu_overwrite', 0):.2g} at 0, "
               f"{f('buffer_store_x4_sgpr_soffset_valu_overwrite', 1):.2g} at 1 (manual: needs none)")
    return {"points": points, "finding": finding}

"""Compile one A16 configuration without launching it and print its ISA counters as JSON (one line).

    FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir> ARCH=gfx950 COMPILE_ONLY=1 python3 isa_probe.py '<cfg json>' m n k
The dump skips FlyDSL's disk cache, so the wall time printed is a full compile of this configuration."""
import json, os, re, sys, time
from pathlib import Path

cfg, m, n, k = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
import torch
from aiter.ops.flydsl.kernels.gemm_a16w16_gfx950 import gemm_a16w16

a = torch.empty((m, k), dtype=torch.bfloat16, device="cuda")
b = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
out = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
t = time.time()
gemm_a16w16(a, b.t(), out=out, user_kwargs=dict(cfg), layout="nt")
torch.cuda.synchronize()
wall = time.time() - t
dump = Path(os.environ["FLYDSL_DUMP_DIR"])
isa = sorted(dump.glob("*/*final_isa.s"), key=lambda p: p.stat().st_mtime)[-1]
s = isa.read_text()
def field(name):
    hit = re.search(rf"^\s*-?\s*\.{name}:\s+(\d+)", s, re.M)
    return int(hit.group(1)) if hit else None
print(json.dumps({"kernel": isa.parent.name, "wall_s": wall, "vgpr_count": field("vgpr_count"),
                  "agpr_count": field("agpr_count"), "vgpr_spill_count": field("vgpr_spill_count"),
                  "group_segment_fixed_size": field("group_segment_fixed_size"),
                  "accum_offset": int(re.search(r"amdhsa_accum_offset (\d+)", s).group(1)),
                  "s_barrier": len(re.findall(r"^\s*s_barrier\s*$", s, re.M)),
                  "scratch_ops": len(re.findall(r"^\s*scratch_(?:load|store)", s, re.M))}))

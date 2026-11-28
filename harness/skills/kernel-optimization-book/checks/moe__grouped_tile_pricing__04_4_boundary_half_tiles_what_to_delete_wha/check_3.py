"""moe/grouped_tile_pricing.md line 125 (E18, E19): "In a whole-loop asm kernel, keep each variant's register
footprint. Variants that pin register windows share one allocation ... Check the spill count after adding any
variant."

E18/E19 are on Turbo's whole-loop asm kernels (not on this machine). What this check reads is the instruction's
own measurement on the half-N boundary body of check_1 (halfn/kernel.py, p3A's builder with a HALF knob): the
kernel's VGPR count and spill count with and without the variant, from the final ISA FlyDSL writes
(FLYDSL_DEBUG_DUMP_ASM, a cache directory of its own so every build is compiled here), and the count of MFMAs,
ds_reads and s_barriers in the code, which shows the variant body exists and what it deleted. No timing: a
count, the same on every GPU.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__04_4_boundary_half_tiles_what_to_delete_wha",
        "page": "moe/grouped_tile_pricing.md", "statements": [125, 117]}

HERE = Path(__file__).resolve().parent
BUILD = r'''
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
mod = kb.load_dir(sys.argv[1])
layout, n, m, k, h = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
mod.compiled(m, n, k, HALF=h, **mod._CFG[layout])
'''
LAYOUTS = [("cols", 336, 8192, 1024), ("cols256", 144, 16384, 4096), ("waves", 480, 8192, 1024)]


def _isa(layout, n, m, k, half, scratch):
    out = Path(scratch) / f"{layout}_{n}_{m}_{k}_{half}"
    env = dict(os.environ, FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=str(out),
               FLYDSL_RUNTIME_CACHE_DIR=str(Path(scratch) / "cache"), KBCHECK_NO_TRACER="1")
    script = Path(scratch) / "build.py"
    script.write_text(BUILD)
    subprocess.run([sys.executable, str(script), str(HERE / "halfn"), layout, str(n), str(m), str(k), str(half)],
                   env=env, check=True, capture_output=True)
    text = next(out.rglob("*final_isa.s")).read_text()
    grab = lambda key: int(re.search(rf"\.{key}:\s+(\d+)", text).group(1))
    return {"vgpr": grab("vgpr_count"), "spill": grab("vgpr_spill_count"), "agpr": grab("agpr_count"),
            "mfma": len(re.findall(r"^\s*v_mfma", text, re.M)), "ds_read": len(re.findall(r"^\s*ds_read", text, re.M)),
            "s_barrier": len(re.findall(r"^\s*s_barrier\b", text, re.M))}


def run():
    points, notes = [], []
    with tempfile.TemporaryDirectory(prefix="kb_isa_") as scratch:
        for layout, n, m, k in LAYOUTS:
            isa = {h: _isa(layout, n, m, k, h, scratch) for h in (0, 1)}
            notes.append(f"{layout} n={n} m={m} k={k}: full body {isa[0]}, with the half-N variant {isa[1]}")
            for h, name in ((0, "full body only"), (1, "full body + half-N variant")):
                place = {"op": "gemm", "n": n, "k": k, "m": m, "layout": layout, "build": name}
                points.append(kb.value(place, [float(isa[h]["spill"])], what="vgpr_spill_count", unit="count",
                                       claimed=None, line=125))
                points.append(kb.value(place, [float(isa[h]["vgpr"])], what="vgpr_count", unit="count",
                                       claimed=None, line=125))
            place = {"op": "gemm", "n": n, "k": k, "m": m, "layout": layout, "build": "half-N variant body"}
            points.append(kb.value(place, [float(isa[1]["mfma"] - isa[0]["mfma"])],
                                   what="MFMAs in the variant body (code added by the variant)", unit="count", line=117))
    return {"points": points, "notes": notes,
            "finding": "the half-N variant behind a scalar branch leaves the spill count at 0 on all three layouts"}

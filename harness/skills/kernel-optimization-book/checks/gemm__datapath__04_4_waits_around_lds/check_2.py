"""gemm/datapath.md §4 "Waits around LDS", lines 140 (E4) and 148 (no evidence cited):

140: "A FLAT (generic-address) access counts in both `vmcnt` and `lgkmcnt`. Waiting `lgkmcnt(0)` after a flat load
from global took 96 ticks against 56 after a `global_load`, and both took about 250 to `vmcnt(0)` on a line read
before (about 1000 on first touch). The lgkm count retires before the data arrives, so `lgkmcnt(0)` alone does not
make a flat load's data ready. Keep hot-loop pointers in the buffer or global address space."

148: "LDS data operands may be AGPRs on gfx950 (`ds_read_b32 a0, v1` and `ds_write_b128 v1, a[0:3]` assemble); only
the address must be a VGPR."

Ruler for 140 (the statement's own, built here): s_memtime ticks inside one wave (probe.hip), from just before the
load to just after the wait, median of REPS launches, each launch inside a kbcheck quiet block; a fresh line per
launch in a buffer evicted by a 512 MiB write ("first"), and the same line read again right after ("again").
"Stale lanes": lanes whose register still held a sentinel right after the wait (data not yet written).
148: llvm-mc -mcpu=gfx950 accepts/rejects each form, and a run of AGPR -> ds_write_b128 -> ds_read_b32 -> AGPR.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "gemm__datapath__04_4_waits_around_lds", "page": "gemm/datapath.md", "statements": [140, 148]}
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPS = 40
WAIT = {"flat_lgkm": "flat_load_dword, s_waitcnt lgkmcnt(0)", "global_lgkm": "global_load_dword, s_waitcnt lgkmcnt(0)",
        "flat_vm": "flat_load_dword, s_waitcnt vmcnt(0)", "global_vm": "global_load_dword, s_waitcnt vmcnt(0)",
        "flat_both": "flat_load_dword, s_waitcnt vmcnt(0) lgkmcnt(0)"}
CLAIM = {("flat_lgkm", "again"): 96, ("global_lgkm", "again"): 56, ("flat_vm", "again"): 244,
         ("global_vm", "again"): 242, ("flat_vm", "first"): 1032, ("global_vm", "first"): 984}


def assembles(line):
    p = subprocess.run(["/opt/rocm/llvm/bin/llvm-mc", "-arch=amdgcn", "-mcpu=gfx950"], input=line + "\n",
                       capture_output=True, text=True)
    return float(p.returncode == 0 and "error" not in p.stderr)


def run():
    import flatprobe
    points = []
    res = flatprobe.flat_probe(REPS)
    for v, d in res.items():
        for when in ("first", "again"):
            place = {"op": "wait probe", "access": WAIT[v], "line": "first read (evicted)" if when == "first"
                     else "read again"}
            points.append(kb.value(place, d[when], what="s_memtime ticks, load issue to wait done", unit="ticks",
                                   claimed=CLAIM.get((v, when)), tolerance_pct=25, original=(v, when) in CLAIM,
                                   line=140))
            points.append(kb.value(dict(place, metric="stale lanes"), [float(d[f"stale_{when}"])],
                                   what=f"lanes (of {64 * REPS}) still holding the sentinel right after the wait",
                                   unit="lanes", line=140))
    for when in ("first", "again"):
        place = {"op": "wait probe", "line": "first read (evicted)" if when == "first" else "read again",
                 "wait": "lgkmcnt(0) after the load"}
        points.append(kb.point(place, res["global_lgkm"][when], res["flat_lgkm"][when],
                               labels=("global_load + lgkmcnt(0)", "flat_load + lgkmcnt(0)"), claim="a",
                               original=when == "again", line=140))
        place = dict(place, wait="vmcnt(0) after the load")
        points.append(kb.point(place, res["global_vm"][when], res["flat_vm"][when],
                               labels=("global_load + vmcnt(0)", "flat_load + vmcnt(0)"), claim="tie",
                               original=True, line=140))
    place = {"op": "wait probe", "line": "read again", "wait": "vmcnt(0) after the load"}
    points.append(kb.point(dict(place, ctl="same arm twice"), res["global_vm"]["again"], res["global_vm"]["again"],
                           labels=("global_load + vmcnt(0)", "global_load + vmcnt(0) (same readings)"),
                           control=True, line=140))

    for form in ("ds_read_b32 a0, v1", "ds_write_b128 v1, a[0:3]", "ds_read_b128 a[0:3], v1",
                 "ds_read_b64_tr_b16 a[0:1], v1", "ds_read_b32 a0, a1", "ds_write_b32 a1, v0"):
        points.append(kb.value({"op": "assembler gfx950", "form": form}, [assembles(form)],
                               what="llvm-mc accepts it (1) or rejects it (0)", unit="flag", line=148))
    points.append(kb.value({"op": "agpr lds roundtrip gfx950", "form": "ds_write_b128 v, a[0:3]; ds_read_b32 a4, v"},
                           [float(flatprobe.agpr_lds())], what="lanes of 64 that read back the value written",
                           unit="lanes", claimed=64, tolerance_pct=0, line=148))
    return {"points": points, "raw": {v: {k: d[k] for k in ("stale_first", "stale_again")} for v, d in res.items()},
            "finding": "see points: wait ticks per access/wait, stale lanes after lgkmcnt(0), AGPR LDS operands"}

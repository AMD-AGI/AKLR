"""moe/grouped_lowprec.md section 2 "The scale preshuffle is a per-call helper kernel", line 68 (evidence E35; E4 not here).

  68: "Count VALU per useful dword, but a high count does not rule out wider stores: (field, E35) in a HIP gather
       kernel, dwordx4 stores in place of scattered 4-byte stores saved 17-30% at 26-66 VALU per useful dword and
       stopped paying near 260."

E35's HIP gather kernel and E4's Turbo MXFP4 preshuffle are not on this machine. gather.hip rebuilds E35's relation:
each thread gathers 8 useful dwords of a 256 B row from a randomly permuted source row, runs PAD rounds of integer
mixing per dword, and stores the 32 B as eight buffer_store_dword (64 lanes 32 B apart per instruction) or as two
buffer_store_dwordx4 at the same addresses. VALU per thread is 13 + 16*PAD in both arms (counted from the ISA by
this check), i.e. 1.6 + 2*PAD per useful dword. Footprints: 8 MiB and 128 MiB of output (as E35), source the same size.
Ruler: kbcheck graph timer (time_arms), cache flushed before each call, one kernel per call. Arms are checked
bit-identical against each other and, at PAD=0, against torch's gather.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "moe__grouped_lowprec__02_2_the_scale_preshuffle_is_a_per_call_hel", "page": "moe/grouped_lowprec.md",
        "statements": [68]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PADS = [0, 4, 12, 32, 64, 128, 256]
SIZES_MIB = [8, 128]


def valu_per_thread(pad: int) -> int:
    out = HERE / "build" / f"gather_p{pad}.s"
    out.parent.mkdir(exist_ok=True)
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "--cuda-device-only", "-S", "-DX4=1", f"-DPAD={pad}",
                    str(HERE / "gather.hip"), "-o", str(out)], check=True, capture_output=True)
    return sum(1 for line in out.read_text().splitlines() if re.match(r"^\s+v_", line))


def run():
    torch.manual_seed(0)
    mods = {(x4, p): Module(HERE / "gather.hip", (f"X4={x4}", f"PAD={p}")) for x4 in (0, 1) for p in PADS}
    valu = {p: valu_per_thread(p) for p in PADS}
    arms, places, bad = {}, {}, []
    keep = []
    for mib in SIZES_MIB:
        rows = mib * 2**20 // 256
        src = torch.randint(-2**31, 2**31 - 1, (rows, 64), dtype=torch.int32, device="cuda")
        idx = torch.randperm(rows, device="cuda").to(torch.int32)
        keep += [src, idx]
        blocks = rows * 8 // 256
        for p in PADS:
            outs = {}
            for x4 in (0, 1):
                dst = torch.empty(rows, 64, dtype=torch.int32, device="cuda")
                keep.append(dst)
                launch = mods[(x4, p)].launcher("gather", blocks, 256, src, idx, dst)
                dst.fill_(0)
                launch()
                torch.cuda.synchronize()
                outs[x4] = dst.clone()
                arms[(mib, p, x4)] = launch
            if not torch.equal(outs[0], outs[1]):
                bad.append(f"{mib}MiB pad{p}: arms differ")
            if p == 0 and not torch.equal(outs[1], src[idx.long()]):
                bad.append(f"{mib}MiB: not the gather")
            del outs
    if bad:
        raise RuntimeError("; ".join(bad))
    timed = {f"{mib}MiB p{p} {'dwordx4' if x4 else 'dword'}": fn for (mib, p, x4), fn in arms.items()}
    timed["128MiB p32 dwordx4 (again)"] = arms[(128, 32, 1)]
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    t = kb.time_arms(task, timed, rounds=16)
    points = []
    for mib in SIZES_MIB:
        for p in PADS:
            per_dword = round(valu[p] / 8, 1)
            place = {"op": "gather_pack_probe", "output_mib": mib, "valu_per_useful_dword": per_dword,
                     "useful_dwords_per_thread": 8}
            claim = "a" if 20 <= per_dword <= 70 else None
            points.append(kb.point(place, t[f"{mib}MiB p{p} dwordx4"], t[f"{mib}MiB p{p} dword"],
                                   labels=("2x buffer_store_dwordx4", "8x scattered buffer_store_dword"),
                                   claim=claim, original=(claim == "a"), line=68))
    points.append(kb.point({"op": "gather_pack_probe", "output_mib": 128, "valu_per_useful_dword": round(valu[32] / 8, 1),
                            "useful_dwords_per_thread": 8},
                           t["128MiB p32 dwordx4"], t["128MiB p32 dwordx4 (again)"],
                           labels=("2x buffer_store_dwordx4", "2x buffer_store_dwordx4 again"), control=True, line=68))
    med = {k: sorted(v)[len(v) // 2] for k, v in t.items()}
    finding = "median us: " + ", ".join(f"{k}={v:.1f}" for k, v in med.items())
    return {"points": points, "finding": finding}

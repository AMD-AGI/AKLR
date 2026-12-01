"""gemm/datapath.md, section "Route here when", line 48 (no evidence cited, "marked": false):

  "... gfx950 has 160 KiB of LDS per CU in 64 banks of 4 bytes, though a `ds_read_b32` conflicts as on 32 (§3)."

The rest of the paragraph points to FlyDSL guides (not a measurement). The hardware clause is measured here on a HIP
probe (lds_bank.hip): each lane of a wave issues ds_read/ds_write of W dwords at dword address lane*stride, 8
instructions then s_waitcnt lgkmcnt(0), ITERS times; 256 workgroups (one per CU). Arms: stride = W (contiguous,
conflict-free), stride 32 dwords, stride 64 dwords.
  - 64 banks x 4 B: stride 64 puts all 64 lanes on one bank group, stride 32 on two, so stride 32 is about half the
    conflict cost of stride 64. 32 banks: both strides put every lane on one bank: stride 32 == stride 64.
  - Ruler: kbcheck's graph timer (time_arms), paired rounds. "excess ratio" = (t32 - t_contig) / (t64 - t_contig)
    per round: 1.0 means 32-bank behaviour, 0.5 means 64-bank behaviour (the metric of E5 in
    flydsl/kernels/flydsl_authoring_method.md, which used clock64 cycles).
  - 160 KiB: the largest static LDS a workgroup can allocate, compile (hipcc) and run (writes every dword, reads the
    last back) among 64 KiB, 160 KiB, 160 KiB + 4 KiB.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "gemm__datapath__00_route_here_when", "page": "gemm/datapath.md", "statements": [48]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ITERS = 1024
# (op, width bits, waves per workgroup)
PLACES = [("read", 32, 1), ("read", 64, 1), ("read", 128, 1), ("read", 32, 4), ("read", 128, 4),
          ("write", 32, 1), ("write", 64, 1), ("write", 128, 1)]


def lds_limit(points):
    out = torch.zeros(1, dtype=torch.int32, device="cuda")
    largest = 0
    for size in (65536, 163840, 163840 + 4096):
        try:
            mod = Module(HERE / "lds_size.hip", defines=(f"BYTES={size}",))
        except subprocess.CalledProcessError:
            continue
        out.zero_()
        with kb.card():
            mod.launcher("lds_fill", 1, 256, out)()
            torch.cuda.synchronize()
        if out.item() == size // 4:
            largest = size
    points.append(kb.value({"op": "lds_alloc", "arch": "gfx950"}, [largest / 1024],
                           what="largest static LDS per workgroup that compiled and ran (of 64, 160, 164 KiB)",
                           claimed=160, unit="KiB", line=48))


def run():
    points = []
    lds_limit(points)
    module = Module(HERE / "lds_bank.hip")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    out = torch.zeros(256 * 256, dtype=torch.int32, device="cuda")
    for op, bits, waves in PLACES:
        name = f"{'rd' if op == 'read' else 'wr'}_b{bits}"
        w = bits // 32
        place = {"op": "lds_probe", "instr": f"ds_{op}_b{bits}", "waves_per_cu": waves}
        arms = {s: module.launcher(name, 256, 64 * waves, out, s, ITERS) for s in (w, 32, 64)}
        labels = {w: f"ds_{op}_b{bits}, lanes contiguous", 32: f"ds_{op}_b{bits}, lane stride 32 dwords",
                  64: f"ds_{op}_b{bits}, lane stride 64 dwords"}
        timed = {labels[s]: arms[s] for s in arms}
        control = (op, bits, waves) == ("read", 32, 1)
        if control:
            timed[labels[64] + " (copy)"] = arms[64]
        t = kb.time_arms(task, timed, rounds=16)
        c, s32, s64 = t[labels[w]], t[labels[32]], t[labels[64]]
        is_b32_read = (op, bits) == ("read", 32)
        claim = ("tie" if is_b32_read else "a") if op == "read" else None
        points.append(kb.point(place, s32, s64, labels=(labels[32], labels[64]), claim=claim, line=48,
                               original=is_b32_read and waves == 1,
                               what="stride 32 vs 64 dwords: tie = 32 banks, stride 32 faster = 64 banks"))
        points.append(kb.value(place, [(a - x) / (b - x) for a, b, x in zip(s32, s64, c)],
                               what="excess ratio (t32 - t_contig)/(t64 - t_contig): 1.0 = 32 banks, 0.5 = 64 banks",
                               claimed=(1.0 if is_b32_read else 0.5) if op == "read" else None, unit="x", line=48,
                               tolerance_pct=10.0 if is_b32_read else 20.0))  # fixed costs pull 64-bank arms below 0.5
        points.append(kb.point(place, c, s64, labels=(labels[w], labels[64]), claim="a", line=48,
                               what="contiguous vs 64-way same-bank: the probe sees conflicts at all"))
        if control:
            points.append(kb.point(place, s64, t[labels[64] + " (copy)"], labels=(labels[64], labels[64] + " (copy)"),
                                   control=True, line=48))
    return {"points": points,
            "finding": "stride-32 vs stride-64 lane addresses per LDS instruction width; excess ratio 1.0 = 32 banks"}

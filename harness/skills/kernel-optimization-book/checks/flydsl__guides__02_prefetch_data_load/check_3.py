"""flydsl/guides.md, section prefetch-data-load, line 72 (unmarked):

  "Arch and accum VGPRs ... share one combined 512-entry occupancy budget per SIMD; occupancy is
   512 / (arch_vgpr_alloc + accum_vgpr_alloc), not 256/max. In the thresholds table the 3-wave tier is a total
   <= 168, not <= 170 ... registers are allocated in granules of 8 ... The Don't "Don't assume occupancy can
   increase" holds on gfx950 with its 512 VGPRs: prefetch buffers that push the total above 256 drop occupancy
   from 2 to 1 wave/SIMD."

Measured on the hardware, not read from a compiler report (FlyDSL 0.5.0 writes no occupancy into its ISA): one
latency-bound loop (one buffer_load_dwordx4 in flight per wave, LLVM unrolling off) whose VGPR count is raised by
`pad` dwordx4 values live across it (loops.make_pad; the loop's own instructions do not change). 12288 waves
(3072 blocks x 256 threads, divisible by 1024 SIMDs x 2, 3, 4 waves; 64 rounds a lane) so no tier leaves a partial last wave.
When the loop is latency-bound, time ~ 1 / resident waves, so the time ratio of two VGPR counts reads the ratio
of their occupancies. VGPR counts are read from each build's ISA metadata (kb.value points).
  512/alloc model: 128 -> 4, 168 -> 3, 172 (alloc 176) -> 2, 250 (alloc 256) -> 2 waves/SIMD
  (pad 64 pushes the arch count past 256: AGPRs or spills, read from the metadata)
  256/max model:   128 -> 2, 168 -> 1, 172 -> 1, 250 -> 1
AGPRs are not used by this kernel: the AGPR half of the statement (rounding 85 + 83 to 88 + 83) is not tested.
"""
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
META = {"order": "flydsl__guides__02_prefetch_data_load", "page": "flydsl/guides.md", "statements": [72]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
BLOCKS, THREADS, ROUNDS = 3072, 256, 64
PADS = (30, 40, 41, 60, 64)
DUMP = tempfile.mkdtemp(prefix="kbcheck_occ_")


def run():
    import torch
    import loops

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    stride = THREADS * 4
    x = torch.randn(BLOCKS * ROUNDS * stride, dtype=torch.float32, device="cuda")
    want = x.view(BLOCKS, ROUNDS, stride).sum(1).reshape(-1)
    arms, vgprs = {}, {}
    for pad in PADS:
        os.environ["FLYDSL_DUMP_IR"] = "1"
        os.environ["FLYDSL_DUMP_DIR"] = DUMP
        os.environ["FLYDSL_RUNTIME_ENABLE_CACHE"] = "0"
        for d in Path(DUMP).iterdir():
            shutil.rmtree(d)
        o = torch.zeros(BLOCKS * stride, dtype=torch.float32, device="cuda")
        launch = loops.launcher(loops.make_pad(pad, stride), BLOCKS, THREADS)
        fn = (lambda launch=launch, o=o: launch(x, o, ROUNDS, torch.cuda.current_stream()))
        fn(); torch.cuda.synchronize()
        isa = next(Path(DUMP).rglob("22_final_isa.s")).read_text()
        vgprs[pad] = (int(re.search(r"\.vgpr_count:\s+(\d+)", isa).group(1)),
                      int(re.search(r"\.agpr_count:\s+(\d+)", isa).group(1)),
                      int(re.search(r"\.vgpr_spill_count:\s+(\d+)", isa).group(1)))
        err = float((o - want).abs().max() / want.abs().max())
        print("pad", pad, "vgpr/agpr/spill", vgprs[pad], "rel err", err, flush=True)
        assert err < 1e-5, (pad, err)
        arms[pad] = fn
    t = kb.time_arms(task, {f"pad{p}": f for p, f in arms.items()} | {"pad40_again": arms[40]}, rounds=16)
    points = []

    def lab(p):
        v, a, s = vgprs[p]
        return f"latency-bound load loop, {v} VGPRs (.vgpr_count, {a} of them AGPRs)"

    def place(p, q):
        return {"op": "flydsl_occupancy", "vgpr_a": vgprs[p][0], "vgpr_b": vgprs[q][0], "waves": BLOCKS * 4,
                "rounds_per_lane": ROUNDS}

    for p in PADS:
        points.append(kb.value({"op": "flydsl_occupancy", "pad_dwordx4": p}, [float(vgprs[p][0])],
                               what="VGPRs (ISA .vgpr_count: arch + AGPRs)", unit="count", line=72))
        points.append(kb.value({"op": "flydsl_occupancy", "pad_dwordx4": p}, [float(vgprs[p][2])],
                               what="VGPR spills", unit="count", line=72))
    points.append(kb.point(place(40, 40), t["pad40"], t["pad40_again"], labels=(lab(40), lab(40) + " (again)"),
                           control=True, line=72))
    # (a, b, claim): 512 model says a has more waves (a faster) except 41 vs 60 (both 2 waves: tie)
    for p, q, claim in ((30, 40, "a"), (40, 41, "a"), (41, 60, "tie"), (30, 60, "a"), (60, 64, "a")):
        points.append(kb.point(place(p, q), t[f"pad{p}"], t[f"pad{q}"], labels=(lab(p), lab(q)), claim=claim,
                               original=(p, q) == (40, 41), line=72))
    for p in PADS:
        print(p, vgprs[p], sorted(t[f"pad{p}"])[8], flush=True)
    return {"points": points, "finding": "time of one latency-bound loop vs its VGPR count (occupancy tiers)"}

"""gemm/small_m.md line 473, section 8 (no evidence cited):
"Subtractive probes must keep the accumulators live and re-derive the pipeline waits, or they also remove the
throttle they did not mean to remove (`attribution.md` §2)."

Arms, all built from the m <= 16 kernel of the delivered Triton GEMM gemm_n6144_k2048/8307d207feb8e734
(tailprobe/kernel.py, one 32-column N tile per workgroup, all K in registers):
  full         the kernel as delivered
  dropA live   subtractive probe: the loads of `a` replaced by a constant, the accumulator still stored
  dropA dead   the same probe, but the accumulator not stored (zeros stored): the dot and the loads of `b` feeding
               it become dead code
The statement says the dead-accumulator probe removes more than the part it meant to remove (the `a` stream), so
it reads faster than the live probe. In Triton the waits are derived by the compiler, so only the "accumulators
live" half is tested here.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__small_m__08_8_correctness_traps_specific_to_small_m", "page": "gemm/small_m.md",
        "statements": [473]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/triton/gemm_n6144_k2048/8307d207feb8e734.json"
# (n, k, m): the delivered kernel's shape at m 1 and 16; a deeper K; B of 8 MiB (over the 4 MiB L2, 64 tiles
# < 256 CUs); B of 2 MiB (inside L2, 32 tiles)
PLACES = [(6144, 2048, 1), (6144, 2048, 16), (6144, 7168, 1), (2048, 2048, 4), (1024, 1024, 1)]


def arm(probe):
    module = kb.load_dir(HERE / "tailprobe")
    module.CFG.update(grid="floor", store="none", probe=probe)
    return module


def run():
    import torch
    points, notes = [], []
    full, live, dead = arm("none"), arm("dropA_live"), arm("dropA_dead")
    for n, k, m in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}], language="triton"))
        case = task.cases[0]
        acc = kb.accuracy(task, full.run, case)["out"]
        assert acc["snr_db"] > 40, (n, k, m, acc)
        # each probe compiled in: its output differs from the full kernel's, the dead one stores zeros
        call = task.kernel_call(case)
        sums = {}
        for label, module in (("full", full), ("live", live), ("dead", dead)):
            call["out"].zero_()
            module.run(**call)
            torch.cuda.synchronize()
            sums[label] = float(call["out"].float().abs().sum())
        assert sums["live"] != sums["full"] and sums["dead"] == 0.0 and sums["live"] > 0, sums
        notes.append(f"n={n} k={k} m={m}: full SNR {acc['snr_db']:.1f} dB; checksums {sums}")
        t = kb.time_kernels(task, case, {"full": full.run, "full again": full.run, "live": live.run,
                                         "dead": dead.run})
        place = {"op": "gemm", "n": n, "k": k, "m": m}
        original = (n, k) == (6144, 2048)
        points.append(kb.point(place, t["live"], t["dead"], line=473, claim="b", original=original,
                               labels=("probe drop-A, accumulator stored", "probe drop-A, accumulator dead")))
        points.append(kb.point(place, t["full"], t["live"], line=473, original=original,
                               labels=("full kernel", "probe drop-A, accumulator stored")))
        if (n, k, m) == PLACES[0]:
            points.append(kb.point(place, t["full"], t["full again"], line=473, control=True,
                                   labels=("full kernel", "full kernel again")))
    return {"points": points, "finding": "; ".join(notes)}

"""flydsl/language/limits.md, section "Open limits", line 44 (no evidence cited; sources S4):

"Block reduce is a first version. `fx.coop` block reduce `WARP_REDUCTIONS` folds the per-warp totals linearly,
every thread walking all `num_warps` slots (TODO: 15 combines at a 1024-thread block); `RAKING` walks contiguous
LDS segments, which the source calls not bank-conflict-free, and its strided variant is "planned, not
implemented"; the op must be commutative (S4). Workaround: for wide blocks, fold the slots in one warp."

The description is read from the installed source (FlyDSL 0.5.0, see the report). What a measurement decides is the
workaround: does folding the warp totals in one warp beat WARP_REDUCTIONS' linear fold on a wide block? Measured on
a FlyDSL RMSNorm of bf16 rows (hidden_size 6144, the rms_norm op of AKLR, baseline aiter), one row per block, which
differs between arms only in the block reduction of the row's sum of squares:
  warp_reductions/      fx.coop.BlockReduce WARP_REDUCTIONS (linear fold, every thread reads all NW slots)
  one_warp_fold/        warp reduce, warp totals to LDS, warp 0 folds the NW slots with an NW-wide warp reduce,
                        writes the total to LDS, second barrier, every thread reads it
  slot_warp_reduce/     warp totals to LDS, every warp reads the NW slots one per lane and folds them with an
                        NW-wide warp reduce (no second barrier)
  raking/, raking_commutative/   the other two policies
at 1024 threads (16 warps, the statement's wide block) and 256 threads (4 warps). Axis: n_tokens, from latency-bound
(4 rows: 4 blocks, the reduce's latency is on the critical path) to bandwidth-bound (8192 rows).
"""
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__language__limits__00_open_limits", "page": "flydsl/language/limits.md", "statements": [44]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/aiter/provider/rms_norm/impls/triton/rmsnorm_hidden_size6144/bda995cb29a0eb2b.json"
TOKENS = [4, 64, 1024, 8192]
MIN_SNR = 90.0  # the delivered Triton kernel reads 95.6 dB at n_tokens=1024; the variants 97-99 dB, inf at 4


def run():
    task = kb.Task(kb.schema_text(T, workloads=[{"n_tokens": n} for n in TOKENS]))
    names = ["warp_reductions", "one_warp_fold", "raking", "raking_commutative",
             "warp_reductions_256", "one_warp_fold_256", "slot_warp_reduce", "slot_warp_reduce_256"]
    k = {n: kb.load_dir(HERE / n) for n in names}
    points, notes = [], []
    for case in task.cases:
        m = int(kb._case_axes(case)["n_tokens"])
        for n in names:
            acc = kb.accuracy(task, k[n].run, case)["normalized"]
            assert acc["snr_db"] >= MIN_SNR, (case, n, acc)
        arms = {n: k[n].run for n in names}
        arms["warp_reductions_again"] = k["warp_reductions"].run
        t = kb.time_kernels(task, case, arms, baseline=False)
        place = lambda **x: {"op": "rms_norm", "hidden_size": 6144, "n_tokens": m, **x}
        L = ("one-warp fold of warp totals", "WARP_REDUCTIONS linear fold")
        points.append(kb.point(place(block_threads=1024), t["one_warp_fold"], t["warp_reductions"], labels=L,
                               claim="a", original=True, line=44))
        points.append(kb.point(place(block_threads=256), t["one_warp_fold_256"], t["warp_reductions_256"],
                               labels=L, claim=None, line=44))
        S = ("slot warp reduce in every warp (no 2nd barrier)", "WARP_REDUCTIONS linear fold")
        points.append(kb.point(place(block_threads=1024), t["slot_warp_reduce"], t["warp_reductions"], labels=S,
                               claim="a", original=True, line=44))
        points.append(kb.point(place(block_threads=256), t["slot_warp_reduce_256"], t["warp_reductions_256"],
                               labels=S, claim=None, line=44))
        points.append(kb.point(place(block_threads=1024), t["raking_commutative"], t["warp_reductions"],
                               labels=("RAKING_COMMUTATIVE_ONLY strided rake", "WARP_REDUCTIONS linear fold"),
                               claim=None, line=44))
        points.append(kb.point(place(block_threads=1024), t["raking"], t["warp_reductions"],
                               labels=("RAKING contiguous rake", "WARP_REDUCTIONS linear fold"), claim=None, line=44))
        points.append(kb.point(place(block_threads=1024), t["warp_reductions_256"], t["warp_reductions"],
                               labels=("256-thread block, WARP_REDUCTIONS", "1024-thread block, WARP_REDUCTIONS"),
                               claim=None, line=44))
        if m in (4, 1024):
            points.append(kb.point(place(block_threads=1024), t["warp_reductions"], t["warp_reductions_again"],
                                   labels=("WARP_REDUCTIONS", "WARP_REDUCTIONS (same arm)"), control=True, line=44))
        notes.append(f"{case}: " + ", ".join(f"{n} {sorted(v)[len(v)//2]:.2f}" for n, v in t.items()))
    return {"points": points, "finding": "; ".join(notes)}

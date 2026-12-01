"""moe/grouped_correctness.md §8, line 124: "Bisect barrier deletions one at a time. (field, E10) ... deleting the
first raced, the second was bit-identical, the third raced ... The safe deletion was also 1.1-2.3% slower. Gate
each deletion by bitwise repetition at the timing shapes."

E10's kernel (Primus-Turbo fork fp8 grouped NT, 489 barriers) is not on this machine. Measured here: the general
relation "a rendezvous that is safe to delete can be worth keeping for speed" on the delivered FlyDSL skinny-M ring
GEMM gemm_n1024_k7168 (339a1e8f). Each of its 4 waves streams its own K range into its own LDS ring, so an opening
rendezvous of all waves at every K line (after the graded vmcnt wait, before the LDS reads) is not needed for
correctness. Arms (folders beside this file): ring_delivered (no K-loop barrier) and ring_loop_barrier (the same
source with that barrier added). Correctness: 10 calls compared bit for bit with the delivered arm's output.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_correctness__08_8_barriers_waits_and_fills", "page": "moe/grouped_correctness.md",
        "statements": [124]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
REPEATS = 10
SHAPES = [(1024, 7168, [4, 8, 64, 128]), (1024, 2048, [8]), (4096, 7168, [8])]


def run():
    import torch
    base = kb.load_dir(HERE / "ring_delivered")
    barrier = kb.load_dir(HERE / "ring_loop_barrier")
    points, notes = [], []
    for n, k, ms in SHAPES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        name = task.output_names()[0]
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            call = task.kernel_call(case)
            with kb.card():
                base.run(**call)
                torch.cuda.synchronize()
                ref = call[name].clone()
                same = 0
                for _ in range(REPEATS):
                    call[name].zero_()
                    barrier.run(**call)
                    torch.cuda.synchronize()
                    same += int(torch.equal(call[name], ref))
            snr = {label: kb.accuracy(task, arm.run, case)[name]["snr_db"] for label, arm in
                   (("delivered", base), ("loop_barrier", barrier))}
            notes.append(f"n={n} k={k} {case}: loop barrier {same}/{REPEATS} bit-identical to delivered; snr {snr}")
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            points.append(kb.value(dict(place, arm="ring_loop_barrier"), [same], what=f"calls of {REPEATS} "
                                   "bit-identical to the arm without the K-loop barrier", claimed=REPEATS,
                                   unit="count", line=124))
            arms = {"no_loop_barrier": base.run, "loop_barrier": barrier.run}
            if (n, k, m) == (1024, 7168, 8):
                arms["no_loop_barrier_again"] = base.run
            t = kb.time_kernels(task, case, arms)
            points.append(kb.point(place, t["loop_barrier"], t["no_loop_barrier"],
                                   labels=("ring, opening rendezvous per K line", "ring, no K-loop barrier"),
                                   claim="a", line=124))
            if "no_loop_barrier_again" in t:
                points.append(kb.point(dict(place, arms="control"), t["no_loop_barrier"], t["no_loop_barrier_again"],
                                       labels=("ring, no K-loop barrier", "ring, no K-loop barrier (again)"),
                                       control=True, line=124))
    print("\n".join(notes))
    return {"points": points, "notes": notes,
            "finding": "; ".join(f"m={p['place']['m']} n={p['place']['n']} k={p['place']['k']}: barrier/no-barrier "
                                 f"{p['ratio']:.3f}" for p in points if p["kind"] == "comparison")}

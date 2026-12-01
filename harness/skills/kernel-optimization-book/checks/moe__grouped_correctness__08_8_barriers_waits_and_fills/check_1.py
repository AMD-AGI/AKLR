"""moe/grouped_correctness.md §8 "Barriers, waits and fills".

line 129: "A graded `vmcnt(N)` counts instructions, not bytes. (field, E11) Narrowing a boundary tile's fill by
dropping one half of it, with the wait unchanged, raced (0 of 10 repeats identical). ... Narrow both halves
(same issue count) or drain fully."
line 124: "Bisect barrier deletions one at a time. (field, E10) ... Gate each deletion by bitwise repetition at the
timing shapes."

E10/E11 were measured on Primus-Turbo fork grouped fp8 GEMMs (not on this machine). The relation of line 129 is a
general one; it is measured here on the delivered FlyDSL skinny-M ring GEMM gemm_n1024_k7168 (339a1e8f), whose
K loop waits with a graded vmcnt(DL * lines_in_flight) where DL = A DMAs + B DMAs issued per K line. At m < 16
the builder already narrows the A fill of the 16-row tile to the rows that exist (DA_EFF = 1 instead of 2) and
lowers DL with it. Arms (folders beside this file, the delivered source plus knobs.py):
  ring_delivered                   narrowed fill, wait counts the instructions issued (the delivered kernel)
  ring_narrow_fill_wait_unchanged  same fill, wait counts one more instruction per line than issued (E11's bug)
  ring_full_fill                   every A row group filled (past-m rows read zero), wait matched
  ring_no_reduce_barrier           the one workgroup barrier (before the cross-wave K reduction) deleted
Correctness ruler: 10 calls on the same inputs, each compared bit for bit with the delivered arm's output, plus
SNR against the baseline (kb.accuracy). Times: kb.time_kernels.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_correctness__08_8_barriers_waits_and_fills", "page": "moe/grouped_correctness.md",
        "statements": [124, 129]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
REPEATS = 10
# (n, k, [m...]): the original shape of the kernel, fewer K steps per tile (J=8 vs 28), 4x the tiles.
SHAPES = [(1024, 7168, [4, 8, 16, 64]), (1024, 2048, [8]), (4096, 7168, [8])]


def repeats(task, run, case, ref):
    import torch
    call = task.kernel_call(case)
    name = task.output_names()[0]
    same = 0
    with kb.card():
        for _ in range(REPEATS):
            call[name].zero_()
            run(**call)
            torch.cuda.synchronize()
            same += int(torch.equal(call[name], ref))
    return same


def run():
    import torch
    arms = {name: kb.load_dir(HERE / name) for name in
            ("ring_delivered", "ring_narrow_fill_wait_unchanged", "ring_full_fill", "ring_no_reduce_barrier")}
    delivered_json = kb.load_impl(TEMPLATE)
    points, notes = [], []
    for n, k, ms in SHAPES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        name = task.output_names()[0]
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            call = task.kernel_call(case)
            with kb.card():
                arms["ring_delivered"].run(**call)
                torch.cuda.synchronize()
            ref = call[name].clone()
            # the builder issues 1 of the tile's 2 A row-group DMAs per K line (m < 16: EDGE; m = 16: TME = 8)
            narrowed = m <= 16
            for label in arms:
                if label == "ring_full_fill" and m not in (4, 8):
                    continue
                if label == "ring_no_reduce_barrier" and m not in (8, 64):
                    continue
                snr = kb.accuracy(task, arms[label].run, case)[name]["snr_db"]
                same = repeats(task, arms[label].run, case, ref)
                place = {"op": "gemm", "n": n, "k": k, "m": m, "arm": label, "fill_narrowed": narrowed}
                line = 124 if label == "ring_no_reduce_barrier" else 129
                racy = label in ("ring_narrow_fill_wait_unchanged", "ring_no_reduce_barrier")
                # The statement: a racy arm differs on every call (E11: 0 of 10 identical); a safe one on none.
                counted, what = (REPEATS - same, "differing from") if racy else (same, "bit-identical to")
                points.append(kb.value(place, [counted], what=f"calls of {REPEATS} {what} the delivered arm's "
                                       "output", claimed=REPEATS,
                                       unit="count", line=line, original=False, snr_db=snr))
                notes.append(f"{case} n={n} k={k} {label}: {same}/{REPEATS} identical, snr {snr:.1f} dB")
            if (n, k) == (1024, 7168):
                snr_json = kb.accuracy(task, delivered_json.run, case)[name]["snr_db"]
                notes.append(f"{case} delivered json snr {snr_json:.1f} dB")
            if (n, k, m) == (1024, 7168, 8):
                runs = {"ring_delivered": arms["ring_delivered"].run,
                        "ring_delivered_again": arms["ring_delivered"].run,
                        "ring_full_fill": arms["ring_full_fill"].run,
                        "ring_narrow_fill_wait_unchanged": arms["ring_narrow_fill_wait_unchanged"].run}
                t = kb.time_kernels(task, case, runs)
                base = {"op": "gemm", "n": n, "k": k, "m": m}
                points.append(kb.point(dict(base, arms="control"), t["ring_delivered"], t["ring_delivered_again"],
                                       labels=("ring, narrowed fill", "ring, narrowed fill (again)"),
                                       control=True, line=129))
                points.append(kb.point(dict(base, arms="narrow_vs_full_fill"), t["ring_delivered"],
                                       t["ring_full_fill"], labels=("ring, narrowed A fill, wait matched",
                                                                    "ring, full A fill, wait matched"),
                                       claim=None, line=129))
                points.append(kb.point(dict(base, arms="wait_matched_vs_unchanged"), t["ring_delivered"],
                                       t["ring_narrow_fill_wait_unchanged"],
                                       labels=("ring, narrowed fill, wait matched",
                                               "ring, narrowed fill, wait one instr/line too loose"),
                                       claim=None, line=129))
    print("\n".join(notes))
    bad = [p for p in points if p.get("kind") == "value" and p["place"]["arm"] != "ring_delivered"]
    return {"points": points, "notes": notes,
            "finding": "; ".join(f"{p['place']['arm']} m={p['place']['m']} n={p['place']['n']} k={p['place']['k']}: "
                                 f"{p['median']:.0f}/{REPEATS} ({p['what']})" for p in bad)}

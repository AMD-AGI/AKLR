"""gemm/attribution.md section 3 (lines 82, 87, 90; evidence E8, E9, E10), measured on a kernel that is here:

  82 "When a part cannot be removed safely, run it one extra time and fold the result back exactly."
  87 "Make the probe a compile-time parameter that appears in the kernel name, and time it against the base in the
      same process. (E8, E9) On an attention kernel, cross-process spread reached 12.9%, which hides a 1-4% margin."
  90 "The margin prices a second copy, not the saving from removing the first. (E9, E10) On an attention kernel, a
      rendezvous that cost +1-4% as an extra copy was slower to remove (+1.2-5.9%), because its reads were covering
      another read's latency."

The original kernel (GLM sparse-MLA decode producer of an aiter fork) is not on this machine. The part probed here is
the same kind of part: the cross-wave fold rendezvous (LDS store of each wave's partial, barrier, partner reads) at
the end of the delivered bf16 GEMM n1024 k7168 (skw path, m 4..128). Arms, each from its own folder, made by
make/make_variants.py, the probe a compile-time constant in the kernel name:
  fold once (base)                 the delivered source, unchanged
  fold twice, exact fold-back      a second store+barrier+reads on its own LDS scratch after the first,
                                   result (s1 + s2) * 0.5 (exact in fp32): passes the accuracy gate
  fold removed (illegal)           no store, barrier or partner reads; each wave stores its own partial (wrong
                                   output by design: the page's 'illegal' probe, a timing bound only)
Line 87's cross-process / cross-placement part: the base's absolute time is read again in the same process after a
4 GiB filler moves the tensors, and across the three runs (kb.value points; per-run medians in the report).
"""
import statistics
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__03_3_additive_probes_do_it_twice_read_the_m", "page": "gemm/attribution.md",
        "statements": [82, 87, 90]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
M_VALUES = [4, 16, 64, 128]


def run():
    import torch

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": m} for m in M_VALUES]))
    arms = {name: kb.load_dir(HERE / name) for name in ("fold_base", "fold_x2", "fold_none")}
    points, notes = [], []
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m, "part": "cross-wave fold rendezvous"}
        acc = {name: kb.accuracy(task, arm.run, case) for name, arm in arms.items()}
        notes.append(f"m={m} accuracy " + ", ".join(f"{k}: {v}" for k, v in acc.items()))
        runs = {"base": arms["fold_base"].run, "x2": arms["fold_x2"].run, "none": arms["fold_none"].run,
                "base_again": arms["fold_base"].run}
        t = kb.time_kernels(task, case, runs)
        points.append(kb.point(place, t["base"], t["x2"], labels=("fold once (base)", "fold twice, exact fold-back"),
                               claim="a", line=87))
        points.append(kb.point(place, t["none"], t["base"], labels=("fold removed (illegal)", "fold once (base)"),
                               claim=None, line=90))
        if m == M_VALUES[0] or m == 128:
            points.append(kb.point(dict(place, compare="control"), t["base"], t["base_again"],
                                   labels=("fold once (base)", "fold once (base) again"), control=True, line=87))
        margin = [x - b for x, b in zip(t["x2"], t["base"])]
        saving = [b - n for b, n in zip(t["base"], t["none"])]
        points.append(kb.value(dict(place, what="margin"), margin, what="us added by the second fold (x2 - base)",
                               line=90))
        points.append(kb.value(dict(place, what="saving"), saving, what="us saved by removing the fold (base - none)",
                               line=90))
        points.append(kb.value(dict(place, placement="filler 0 GiB"), t["base"], what="base us, placement 0",
                               line=87))
        # another placement of the same inputs in the same process: a 4 GiB filler before new tensors
        filler = torch.empty(4 << 30, dtype=torch.uint8, device="cuda")
        t2 = kb.time_kernels(task, case, {"base": arms["fold_base"].run, "x2": arms["fold_x2"].run})
        del filler
        points.append(kb.value(dict(place, placement="filler 4 GiB"), t2["base"], what="base us, placement 4 GiB",
                               line=87))
        points.append(kb.point(dict(place, placement="filler 4 GiB"), t2["base"], t2["x2"],
                               labels=("fold once (base)", "fold twice, exact fold-back"), claim="a", line=87))
        notes.append(f"m={m}: base {statistics.median(t['base']):.3f} / x2 {statistics.median(t['x2']):.3f} / "
                     f"none {statistics.median(t['none']):.3f} us; after filler base {statistics.median(t2['base']):.3f}"
                     f" x2 {statistics.median(t2['x2']):.3f}")
    return {"points": points, "finding": "; ".join(notes)}

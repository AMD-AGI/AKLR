"""Ruler order ruler__timing_across_processes_and_containers (the test harness /exp/kbcheck.py), statements 1 and 3,
cause (b): where the inputs sit in GPU memory.

line 1: "The ratio of two kernels of the fp8 paged MQA logits op at one shape (64 heads, page 64, n_pages 111670, batch
         4..512) read in one process is reproduced, within 2%, by another process, by a process in another container
         and on another GPU."
line 3: "Where the KV pool sits in GPU memory (what was allocated before it in the process) does not move the time of a
         paged-gather kernel by more than 2%."

One process, four copies of the same timing inputs, with a filler tensor of 0, 1, 4 and 16 GiB allocated (and held)
before each: the delivered FlyDSL whole-page kernel (db2a9417) and aiter's deepgemm_fp8_paged_mqa_logits both read
the SAME copy (no allocation difference between the arms), eight arms in one time_arms call. A point per copy is
the kernel pair on that copy; a point per copy is the same kernel on that copy against copy 0 (the claim of line 3:
'tie'). If line 1 held, the pair's ratio would be the same on every copy: a process, a container or a GPU differ
from each other in nothing a kernel can see but where its inputs land.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import _probe as P  # noqa: E402  (imports kbcheck first)
import kbcheck as kb  # noqa: E402

META = {"order": "ruler__timing_across_processes_and_containers", "page": "(the test harness, /exp/kbcheck.py)",
        "statements": [1, 3]}

BATCHES = [8, 32, 512]
FILLERS_GIB = [0, 1, 4, 16]
X, Y = "flydsl whole-page", "aiter baseline"


def run():
    import torch

    kernel = kb.load_impl(P.MQA)
    task = P.mqa_task(BATCHES)
    baseline = task.contract.baseline.baseline
    points, ratios = [], {}
    for case in task.cases:
        b = int(case.split(",")[0].split("=")[1])
        place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "page_size": 64, "batch": b, "n_pages": P.N_PAGES,
                 "max_blocks": P.MB}
        acc = kb.accuracy(task, kernel.run, case)["logits"]
        assert acc["snr_db"] >= 30.0, acc
        held, arms = [], {}
        for gib in FILLERS_GIB:
            if gib:
                held.append(torch.empty(gib * 2**30, dtype=torch.uint8, device="cuda"))
            (api, call), = P.copies(task, case, n=1)
            arms[f"{X} @after {gib} GiB"] = lambda call=call: kernel.run(**call)
            arms[f"{Y} @after {gib} GiB"] = lambda api=api: baseline(**api)
            if gib == 0 and b == 32:
                arms[f"{X} @after 0 GiB, 2nd label"] = lambda call=call: kernel.run(**call)
        times = kb.time_arms(task, arms)
        for gib in FILLERS_GIB:
            x, y = times[f"{X} @after {gib} GiB"], times[f"{Y} @after {gib} GiB"]
            pt = kb.point({**place, "inputs": f"one copy, after a {gib} GiB filler"}, x, y, labels=(X, Y), line=1)
            points.append(pt)
            ratios.setdefault(b, []).append(pt["ratio"])
            if gib:
                for lab in (X, Y):
                    points.append(kb.point({**place, "inputs": f"copy after {gib} GiB against copy after 0 GiB"},
                                           times[f"{lab} @after 0 GiB"], times[f"{lab} @after {gib} GiB"],
                                           labels=(f"{lab} on copy after 0 GiB", f"{lab} on copy after {gib} GiB"),
                                           claim="tie", line=3))
        del held
        if b == 32:
            k = f"{X} @after 0 GiB"
            points.append(kb.point({**place, "inputs": "one copy"}, times[k], times[f"{k}, 2nd label"],
                                   labels=(X, f"{X}, 2nd label"), control=True, line=1))
    spread = "; ".join(f"batch {b}: {min(r):.3f}-{max(r):.3f} (max/min {max(r) / min(r):.3f})" for b, r in ratios.items())
    return {"points": points, "finding": f"aiter/flydsl on shared inputs across four placements: {spread}"}

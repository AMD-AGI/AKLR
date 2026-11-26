"""Ruler order ruler__timing_across_processes_and_containers (the test harness /exp/kbcheck.py), statements 1-3:

line 1: "The ratio of two kernels of the fp8 paged MQA logits op at one shape (64 heads, page 64, n_pages 111670, batch
         4..512) read in one process is reproduced, within 2%, by another process, by a process in another container
         and on another GPU."
line 2: "The timing inputs of a paged MQA logits task (the block table and the page ids of each request) are the same in
         every process that builds the task from the same schema and workload."
line 3: "Where the KV pool sits in GPU memory (what was allocated before it in the process) does not move the time of a
         paged-gather kernel by more than 2%."

The delivered FlyDSL whole-page kernel (db2a9417) and aiter's deepgemm_fp8_paged_mqa_logits (the op's baseline), each
on two copies of the same timing inputs (copy 1 allocated first, copy 2 second: same values, another allocation),
four arms in one time_arms call. Points: the ruler's own pairing (kernel on copy 1, aiter on copy 2, which is what
kb.time_kernels(..., baseline=True) does), both kernels on the same copy, and each kernel on copy 2 against copy 1
(no kernel difference: the allocation alone; the statement of line 3 says 'tie'). A value point per case says
whether the block table and pool drawn here have the hash drawn on the author's GPU (line 2).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import _probe as P  # noqa: E402  (imports kbcheck first)
import kbcheck as kb  # noqa: E402

META = {"order": "ruler__timing_across_processes_and_containers", "page": "(the test harness, /exp/kbcheck.py)",
        "statements": [1, 2, 3]}

BATCHES = [8, 32, 256, 512]
# sha1 (first 12 hex) of block_tables and kv_cache as drawn on the author's GPU, 2026-11-26, from this schema
HASHES = {8: ("b9b7c05af917", None), 32: ("c887f04feae3", None), 256: ("6bf9efd5f432", "c7488e9d6fce"),
          512: ("67e0b106c97f", None)}
SNR_DB = 30.0
X, Y = "flydsl whole-page", "aiter baseline"


def run():
    kernel = P.kb.load_impl(P.MQA)
    task = P.mqa_task(BATCHES)
    points, notes = [], []
    for case in task.cases:
        b = int(case.split(",")[0].split("=")[1])
        place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "page_size": 64, "batch": b, "n_pages": P.N_PAGES,
                 "max_blocks": P.MB}
        acc = kb.accuracy(task, kernel.run, case)["logits"]
        if not acc.get("snr_db", 0) >= SNR_DB:
            notes.append(f"{case}: accuracy {acc} below {SNR_DB} dB, not timed")
            continue
        times, desc = P.read_case(task, case, kernel.run, X)
        points += P.points_of(place, times, X, Y, line=1, snr_db=acc["snr_db"])
        for pt in points[-2:]:
            pt["line"] = 3
        bt = desc["copy1"]["block_tables"]["sha1"]
        same = bt == HASHES[b][0] and bt == desc["copy2"]["block_tables"]["sha1"]
        if HASHES[b][1]:
            same = same and desc["copy1"]["kv_cache"]["sha1"] == HASHES[b][1]
        points.append(kb.value({**place, "input": "block_tables sha1"}, [1.0 if same else 0.0], line=2,
                               what="timing inputs equal to the author's draw (1 = same hash)", claimed=1.0,
                               unit="", tolerance_pct=0.0, sha1=bt))
        notes.append(f"b{b}: {X} {desc['copy1']['kv_cache']['ptr_hex']}/{desc['copy2']['kv_cache']['ptr_hex']}")
    # the ruler's floor: one arm, one copy, two labels
    case = task.cases[1]
    (api1, call1), = P.copies(task, case, n=1)
    times = kb.time_arms(task, {"k": lambda: kernel.run(**call1), "k2": lambda: kernel.run(**call1)})
    points.append(kb.point({"op": "fp8_paged_mqa_logits", "batch": 32, "n_pages": P.N_PAGES}, times["k"], times["k2"],
                           labels=(X, f"{X}, 2nd label"), control=True, line=1))
    alloc = [p for p in points if p.get("kind") == "comparison" and p["place"].get("pairing") == "allocation"]
    worst = max(alloc, key=lambda p: abs(p["gap_pct"]))
    return {"points": points, "finding": (
        f"the same kernel on a second allocation of the same inputs reads up to {worst['gap_pct']:+.1f}% "
        f"({worst['labels'][0]}, batch {worst['place']['batch']}); " + "; ".join(notes))}

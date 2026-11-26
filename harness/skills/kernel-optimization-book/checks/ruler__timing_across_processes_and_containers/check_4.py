"""Ruler order ruler__timing_across_processes_and_containers (the test harness /exp/kbcheck.py), statement 1, causes
(c) another process holding GPU memory and (d) the order of the cases inside one process.

line 1: "The ratio of two kernels of the fp8 paged MQA logits op at one shape (64 heads, page 64, n_pages 111670, batch
         4..512) read in one process is reproduced, within 2%, by another process, by a process in another container
         and on another GPU."

check_1 reads batch 8, 32, 256, 512 in that order with nothing but the lane's pad holding memory. This check reads
batch 512, 32, 8 in that order while a second process (holder.py, beside this file) holds a 4096 x 4096 bf16 pair and
issues no GPU work, as a pad does: the same kernel pair, the same seeded inputs (check_1's hashes), the same pairings.
Compare each point with check_1's point of the same batch and pairing; a gap between them is what (c) and (d) move.
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/exp")
import _probe as P  # noqa: E402  (imports kbcheck first)
import kbcheck as kb  # noqa: E402

META = {"order": "ruler__timing_across_processes_and_containers", "page": "(the test harness, /exp/kbcheck.py)",
        "statements": [1]}

BATCHES = [8, 32, 512]
X, Y = "flydsl whole-page", "aiter baseline"


def run():
    holder = subprocess.Popen([sys.executable, str(HERE / "holder.py"), "1800"], stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "ready"
        kernel = kb.load_impl(P.MQA)
        task = P.mqa_task(BATCHES)
        points = []
        for case in reversed(task.cases):
            b = int(case.split(",")[0].split("=")[1])
            place = {"op": "fp8_paged_mqa_logits", "n_heads": 64, "page_size": 64, "batch": b, "n_pages": P.N_PAGES,
                     "max_blocks": P.MB, "condition": "cases 512->8, another process holds 64 MiB"}
            acc = kb.accuracy(task, kernel.run, case)["logits"]
            assert acc["snr_db"] >= 30.0, acc
            times, _ = P.read_case(task, case, kernel.run, X)
            points += P.points_of(place, times, X, Y, line=1, snr_db=acc["snr_db"])
            if b == 32:
                (api1, call1), = P.copies(task, case, n=1)
                t = kb.time_arms(task, {"k": lambda: kernel.run(**call1), "k2": lambda: kernel.run(**call1)})
                points.append(kb.point({**place, "pairing": "control"}, t["k"], t["k2"],
                                       labels=(X, f"{X}, 2nd label"), control=True, line=1))
    finally:
        holder.kill()
        holder.wait()
    sh = {p["place"]["batch"]: p["ratio"] for p in points if p["place"].get("pairing") == "shared inputs, copy1"}
    return {"points": points, "finding": "aiter/flydsl on one copy, cases in reverse order with a 64 MiB holder: "
            + ", ".join(f"batch {b}: {r:.3f}" for b, r in sorted(sh.items()))}

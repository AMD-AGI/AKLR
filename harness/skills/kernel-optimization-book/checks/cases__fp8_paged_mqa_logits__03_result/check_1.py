"""cases/fp8_paged_mqa_logits.md, section Result, line 250 (E5):

"| Speedup *(field, E5)* | 1.046-1.110 | 1.206-1.301 | 1.327-1.390 | 1.296-1.311 | 1.203-1.257 | 1.241-1.269 |
  1.434-1.674 | 1.572-1.727 | 1.796-1.837 |"   (batch 1, 2, 4, 8, 16, 32, 64, 128, 256; 64 heads, page 64)

The delivered FlyDSL kernel (db2a9417) against aiter's deepgemm_fp8_paged_mqa_logits (the op's baseline) at one pool
size of the table per batch (n_pages 111670, max_blocks 4097, every batch has it), both arms on the same tensors, at
two placements inside the process (a copy after a 0 GiB and one after a 4 GiB filler). Each place's axes are read
from the case string, never paired with a list by position.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import _mqa as M  # noqa: E402
import kbcheck as kb  # noqa: E402

META = {"order": "cases__fp8_paged_mqa_logits__03_result", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [250]}

TABLE = {1: (1.046, 1.110), 2: (1.206, 1.301), 4: (1.327, 1.390), 8: (1.296, 1.311), 16: (1.203, 1.257),
         32: (1.241, 1.269), 64: (1.434, 1.674), 128: (1.572, 1.727), 256: (1.796, 1.837)}
N_PAGES, MB = 111670, 4097


def run():
    kernel = kb.load_impl(M.KERNEL)
    task = kb.Task(kb.schema_text(M.KERNEL, workloads=[
        {"batch": b, "n_pages": N_PAGES, "max_blocks": MB, "max_seq_len": 64 * MB} for b in TABLE]))
    points, notes = [], []
    for case in task.cases:
        b = M.axes_of(case)["batch"]
        pts, note = M.measure(task, kernel, case, line=250, original=True, control=(b == 1),
                              extra={"table_range": list(TABLE[b])})
        points += pts
        notes.append(note + f" (table {TABLE[b][0]}-{TABLE[b][1]})")
    return {"points": points, "finding": "; ".join(notes)}

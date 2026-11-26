"""cases/fp8_paged_mqa_logits.md, section Result, line 250 (E5) and line 252 ("61 of the 61 sizes read 1.03 or more"),
along the context axis: every size of the table has max_blocks 4097 (262,208 tokens a request). check_2 read the
kernel 1.26x slower than aiter at batch 64 with max_blocks 512; this check finds where along max_blocks the sign
turns (the kernel's band body needs max_blocks >= 1024, _BAND_MIN_BLOCKS) and whether short contexts turn it at
other batches too. Delivered FlyDSL kernel (db2a9417) against aiter, both on the same tensors, two placements.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import _mqa as M  # noqa: E402
import kbcheck as kb  # noqa: E402

META = {"order": "cases__fp8_paged_mqa_logits__03_result", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [250, 252]}

PLACES = [(1, 111670, 512), (8, 111670, 512), (64, 111670, 1024), (64, 111670, 2048), (256, 111670, 512)]


def run():
    kernel = kb.load_impl(M.KERNEL)
    task = kb.Task(kb.schema_text(M.KERNEL, workloads=[
        {"batch": b, "n_pages": p, "max_blocks": mb, "max_seq_len": 64 * mb} for b, p, mb in PLACES]))
    points, notes = [], []
    for case in task.cases:
        b = M.axes_of(case)["batch"]
        pts, note = M.measure(task, kernel, case, line=250, original=False, control=(b == 8))
        points += pts
        notes.append(note)
    return {"points": points, "finding": "; ".join(notes)}

"""cases/fp8_paged_mqa_logits.md, section Result, line 252 (E4, E1), and line 250 away from its sizes:

"61 of the 61 sizes read 1.03 or more ... A separate run of this kernel, earlier than the table's and on FlyDSL
 0.3.4.1 ... reads 1.030-1.809 over its 61 sizes, batch 1 at 1.030-1.134, the 262,144-page sizes at 1.030 (batch 1),
 1.240 (16) and 1.409 (64) (E4)."

The delivered FlyDSL kernel (db2a9417) against aiter at the 262,144-page sizes of E4 (batch 1, 16, 64), and at
places across the axes the speedup could turn on: a pool that fits the 256 MiB MALL (6621 pages = 56 MB) at batch 1
and 64, shorter contexts (max_blocks 512 < the kernel's _BAND_MIN_BLOCKS 1024, so batch 64 takes the slice body
instead of the band body), and batch 512 (beyond the table). Both arms on the same tensors, two placements.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import _mqa as M  # noqa: E402
import kbcheck as kb  # noqa: E402

META = {"order": "cases__fp8_paged_mqa_logits__03_result", "page": "cases/fp8_paged_mqa_logits.md",
        "statements": [252, 250]}

# (batch, n_pages, max_blocks): line 252's places, then the other places (tested against line 250's claim)
E4 = {(1, 262144, 4097): 1.030, (16, 262144, 4097): 1.240, (64, 262144, 4097): 1.409}
OTHER = [(1, 6621, 4097), (64, 6621, 4097), (64, 111670, 512), (512, 111670, 4097)]


def run():
    kernel = kb.load_impl(M.KERNEL)
    task = kb.Task(kb.schema_text(M.KERNEL, workloads=[
        {"batch": b, "n_pages": p, "max_blocks": mb, "max_seq_len": 64 * mb} for b, p, mb in list(E4) + OTHER]))
    points, notes = [], []
    for case in task.cases:
        a = M.axes_of(case)
        key = (a["batch"], a["n_pages"], a["max_blocks"])
        if key in E4:
            pts, note = M.measure(task, kernel, case, line=252, original=True, control=(key[0] == 16),
                                  extra={"e4_reads": E4[key]})
            note += f" (E4 {E4[key]})"
        else:
            pts, note = M.measure(task, kernel, case, line=250, original=False)
        points += pts
        notes.append(note)
    return {"points": points, "finding": "; ".join(notes)}

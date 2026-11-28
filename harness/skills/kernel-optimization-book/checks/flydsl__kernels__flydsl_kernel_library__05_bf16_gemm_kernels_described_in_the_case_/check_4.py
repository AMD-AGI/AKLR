"""flydsl/kernels/flydsl_kernel_library.md line 110 ("All are deterministic") and line 122 (N 1536 x K 7168:
"flags compared against a per-dispatch tag (`llvm.amdgcn.dispatch.id`), so nothing is reset per call").

n1536's folds need all 256 workgroups resident; when a wait runs out of its 2^22 polls it sums whatever the
slots hold and stores it (kernel.py of 3710ec19de2ec868, the wait loops and the sum after them): a finite wrong
value, no NaN. This check repeats the call at m 893 (every workgroup folds its share after all arrive) and m 64
with HOGS of 256 CUs' LDS held by another stream for 3 s (detcheck.stress), 6 times each and at 240, 248 and 252
hogs, and counts the output elements that differ from the idle-GPU output, the NaN among them and the largest
finite error. Plus the ruler's control.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("FLYDSL_RUNTIME_CACHE_DIR", tempfile.mkdtemp(prefix="kb_flyc_"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

import detcheck  # noqa: E402

META = {"order": "flydsl__kernels__flydsl_kernel_library__05_bf16_gemm_kernels_described_in_the_case_",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [110, 122]}
IMPL = "3710ec19de2ec868.json"


def run():
    points, notes = [], []
    for hogs in (240, 248, 252):
        detcheck.HOGS = hogs
        for rep in range(6):
            got, said = detcheck.stress(122, 1536, 7168, [64, 893], impl=IMPL,
                                        label=f"delivered FlyDSL n1536 k7168, repeat {rep}")
            points += got
            notes += said
    task = kb.Task(kb.schema_text(detcheck.IMPLS / "gemm_n1536_k7168" / IMPL, workloads=[{"m": 893}]))
    kernel = kb.load_impl(detcheck.IMPLS / "gemm_n1536_k7168" / IMPL)
    t = kb.time_kernels(task, "m=893", {"label 1": kernel.run, "label 2": kernel.run})
    points.append(kb.point({"op": "gemm", "n": 1536, "k": 7168, "m": 893}, t["label 1"], t["label 2"],
                           labels=("n1536 kernel, label 1", "n1536 kernel, label 2"), control=True, line=110))
    for note in notes:
        print(note, flush=True)
    return {"points": points, "notes": notes,
            "finding": "n1536 under hogs: per repeat, differing / NaN elements and the largest finite error"}

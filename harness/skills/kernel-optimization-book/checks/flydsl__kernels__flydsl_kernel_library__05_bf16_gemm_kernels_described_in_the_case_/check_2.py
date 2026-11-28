"""flydsl/kernels/flydsl_kernel_library.md, section "bf16 GEMM kernels described in the case pages".

Line 110: "All are deterministic (no atomics)" for the band-stream and short-K kernels of the table (lines 125-128,
132, 134-136, 138-140): the same three measurements as check_1.py (bitwise repeats on the idle GPU beside aiter's
baseline; atomic instructions in the compiled code objects; the one kernel with a cross-workgroup fold, N 7168 x
K 4224 at m 49-112, under 248 CUs' LDS held by another stream, with N 7168 x K 1792, which has no fold, beside it),
and the ruler's control.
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
        "page": "flydsl/kernels/flydsl_kernel_library.md",
        "statements": [110, 125, 126, 127, 128, 132, 134, 135, 136, 138, 139, 140]}

KERNELS = [
    (125, 7168, 768, [8, 24, 64, 893], "be15706702063e46.json", None),
    (126, 7168, 1536, [8, 64, 893, 9397], "f3ec187fc9c5a36c.json", None),
    (127, 7168, 1792, [7, 49, 98], "7d7726114b81911d.json", None),
    (128, 1536, 128, [8, 893, 16384], "d04dde8be68a2a26.json", None),
    (132, 7168, 3584, [8, 64, 893], "be432950b9f3a8de.json", None),
    (134, 18432, 1536, [8, 64, 112], None, "retired_n18432_k1536"),
    (135, 163840, 256, [1, 8, 14], "23e2302f084044da.json", None),
    (136, 20480, 7168, [7, 40, 112], None, "retired_n20480_k7168"),
    (138, 7168, 4224, [8, 56, 112, 893], "f7a3f49e5153c70f.json", None),
    (139, 2304, 1536, [893, 16384], "595f5d5c86d5c218.json", None),
    (140, 3072, 512, [35107], "fa4e12923a15c59a.json", None),
]
STRESS = {138: [56, 112], 127: [49]}


def run():
    points, notes = [], []
    control_at = None
    for line, n, k, ms, impl, folder in KERNELS:
        label = (f"retired FlyDSL n{n} k{k} (git 879befe0^)" if folder else f"delivered FlyDSL n{n} k{k}")
        got, said, task, kernel = detcheck.measure(line, n, k, ms, impl=impl, folder=folder, label=label,
                                                   baseline=True)
        points += got
        notes += said
        if line == 127:
            control_at = (task, kernel)
    for line, n, k, ms, impl, folder in KERNELS:
        if line in STRESS:
            label = (f"retired FlyDSL n{n} k{k} (git 879befe0^)" if folder else f"delivered FlyDSL n{n} k{k}")
            got, said = detcheck.stress(line, n, k, STRESS[line], impl=impl, folder=folder, label=label)
            points += got
            notes += said
    task, kernel = control_at
    case = [c for c in task.cases if c == "m=49"][0]
    t = kb.time_kernels(task, case, {"k1792 band kernel, label 1": kernel.run,
                                     "k1792 band kernel, label 2": kernel.run})
    points.append(kb.point({"op": "gemm", "n": 7168, "k": 1792, "m": 49}, t["k1792 band kernel, label 1"],
                           t["k1792 band kernel, label 2"],
                           labels=("k1792 band kernel, label 1", "k1792 band kernel, label 2"),
                           control=True, line=110))
    for note in notes:
        print(note, flush=True)
    return {"points": points, "notes": notes,
            "finding": "see notes: per kernel and m, the differing elements on the idle GPU and under the hogs, "
                       "and the atomic instructions of each code object"}

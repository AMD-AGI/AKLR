"""flydsl/kernels/flydsl_kernel_library.md, section "bf16 GEMM kernels described in the case pages".

Line 110: "FlyDSL bf16 GEMM kernels written for one (N, K) each. All are deterministic (no atomics): the nearest
worked designs for a new bf16 GEMM." (no evidence cited). This check covers the split-K kernels of the table
(K 7168 and K 35840: lines 119-124, 129-131, 133, 137), at m that reach every fold form their tables use:

1. idle GPU: each kernel called 12 times per m on the same inputs, sizes interleaved, scratch poisoned before
   every call; outputs compared bitwise with the first (statement: 0 differ). aiter's baseline, called the same
   way, beside it.
2. the compiled code objects disassembled: atomic instructions counted (statement: none).
3. not the whole GPU: 248 of 256 CUs' LDS held by another stream's kernel for 3 s while the call runs (detcheck.
   stress). A fold that waits on workgroups that cannot be resident then hits its poll bound.
4. the ruler's control (timing of one kernel under two labels).
Rows' code descriptions (what each kernel's code does) were read from the sources, not measured: see the report.
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("FLYDSL_RUNTIME_CACHE_DIR", tempfile.mkdtemp(prefix="kb_flyc_"))  # fresh: compiled here
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

import detcheck  # noqa: E402

META = {"order": "flydsl__kernels__flydsl_kernel_library__05_bf16_gemm_kernels_described_in_the_case_",
        "page": "flydsl/kernels/flydsl_kernel_library.md",
        "statements": [110, 119, 120, 121, 122, 123, 124, 129, 130, 131, 133, 137]}

# line, n, k, m (one per fold form of the kernel's table), delivered definition or retired folder
KERNELS = [
    (119, 144, 7168, [8, 64, 112, 893, 2732], "f8ab3dbed316f795.json", None),
    (120, 768, 7168, [7, 14, 56, 98], None, "retired_n768_k7168"),
    (121, 1280, 7168, [8, 32, 64, 893, 2732], "67a621bfd7700a60.json", None),
    (122, 1536, 7168, [8, 16, 64, 893, 2732], "3710ec19de2ec868.json", None),
    (123, 2112, 7168, [8, 24, 40, 112, 893], "8fccc9b8902f6794.json", None),
    (124, 3584, 7168, [7, 21, 56, 98], "f3de6a469554a6d5.json", None),
    (129, 6016, 7168, [8, 32, 64, 893], "e9a0bad67ca29740.json", None),
    (130, 6144, 7168, [8, 48, 112, 893], "d0569f6d21f1ccad.json", None),
    (131, 6288, 7168, [8, 32, 60, 893], "f1dc78b3e8b7c074.json", None),
    (133, 8448, 7168, [8, 56, 112, 2732], "a70dee38ba003870.json", None),
    (137, 7168, 35840, [8, 64, 893, 2732], "7a3e4369839c9930.json", None),
]
# under the hogs: the m whose folds wait on other workgroups (n144's waits have no bound: it waits for the hogs)
STRESS = {119: [64, 893], 120: [56], 121: [64, 893], 122: [16, 64, 893], 123: [24, 64, 893], 124: [21, 56, 98],
          129: [32, 64], 130: [32, 64], 131: [32, 60], 133: [64], 137: [64, 893]}


def run():
    points, notes = [], []
    control_at = None
    for line, n, k, ms, impl, folder in KERNELS:
        label = (f"retired FlyDSL n{n} k{k} (git 879befe0^)" if folder else f"delivered FlyDSL n{n} k{k}")
        got, said, task, kernel = detcheck.measure(line, n, k, ms, impl=impl, folder=folder, label=label,
                                                   baseline=True)
        points += got
        notes += said
        if line == 122:
            control_at = (task, kernel)
    for line, n, k, ms, impl, folder in KERNELS:
        if line in STRESS:
            label = (f"retired FlyDSL n{n} k{k} (git 879befe0^)" if folder else f"delivered FlyDSL n{n} k{k}")
            got, said = detcheck.stress(line, n, k, STRESS[line], impl=impl, folder=folder, label=label)
            points += got
            notes += said
    task, kernel = control_at
    case = [c for c in task.cases if c == "m=64"][0]
    t = kb.time_kernels(task, case, {"n1536 kernel, label 1": kernel.run, "n1536 kernel, label 2": kernel.run})
    points.append(kb.point({"op": "gemm", "n": 1536, "k": 7168, "m": 64}, t["n1536 kernel, label 1"],
                           t["n1536 kernel, label 2"], labels=("n1536 kernel, label 1", "n1536 kernel, label 2"),
                           control=True, line=110))
    for note in notes:
        print(note, flush=True)
    return {"points": points, "notes": notes,
            "finding": "see notes: per kernel and m, the differing elements on the idle GPU, under the hogs, and "
                       "the atomic instructions of each code object"}

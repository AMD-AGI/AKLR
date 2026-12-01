"""flydsl/kernels/flydsl_kernel_library.md, section "bf16 GEMM kernels described in the case pages", line 110:
"... the nearest worked designs for a new bf16 GEMM", and rows 120 (N 768 x K 7168), 134 (N 18432 x K 1536) and
136 (N 20480 x K 7168). Those three kernels are no longer delivered: commit 879befe0 made their definitions
kernel-less ("On no workload do they reach 1.05 over aiter v0.1.29"). Their sources, recovered from 879befe0^,
are in this folder. This check times each against aiter's baseline as AKLR calls it, at the smallest, a middle
and the largest m of its sizes, plus the ruler's control.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
IMPLS = kb.AKLR_ROOT / "aklr/plugins/aiter/provider/gemm/impls/flydsl"
META = {"order": "flydsl__kernels__flydsl_kernel_library__05_bf16_gemm_kernels_described_in_the_case_",
        "page": "flydsl/kernels/flydsl_kernel_library.md", "statements": [110, 120, 134, 136]}

RETIRED = [
    (120, 768, 7168, "0de3ea7c7da9a2a2.json", "retired_n768_k7168", [7, 56, 98],
     "split-K 16 with appended reducer workgroups (retired n768)"),
    (134, 18432, 1536, "97c1381ae4b85029.json", "retired_n18432_k1536", [8, 64, 112],
     "one workgroup per CU streaming a 72-column band (retired n18432)"),
    (136, 20480, 7168, "48670711f8da2a3d.json", "retired_n20480_k7168", [7, 56, 112],
     "one workgroup per CU streaming an 80-column band (retired n20480)"),
]


def run():
    points, notes = [], []
    for line, n, k, schema, folder, ms, label in RETIRED:
        task = kb.Task(kb.schema_text(IMPLS / f"gemm_n{n}_k{k}" / schema, workloads=[{"m": m} for m in ms]))
        kernel = kb.load_dir(HERE / folder)
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            acc = kb.accuracy(task, kernel.run, case)["out"]
            t = kb.time_kernels(task, case, {label: kernel.run}, baseline=True)
            place = {"op": "gemm", "n": n, "k": k, "m": m}
            points.append(kb.point(place, t[label], t["baseline"], labels=(label, "aiter v0.1.29 tuned bf16 GEMM"),
                                   claim=None, line=line, snr_db=acc.get("snr_db")))
            notes.append(f"n{n} k{k} m{m}: snr {acc.get('snr_db'):.1f} dB, retired {kb.summary(t[label])['median']:.2f} us"
                         f" vs baseline {kb.summary(t['baseline'])['median']:.2f} us")
            if line == 120 and m == 56:
                c = kb.time_kernels(task, case, {"label 1": kernel.run, "label 2": kernel.run})
                points.append(kb.point(place, c["label 1"], c["label 2"],
                                       labels=(f"{label}, label 1", f"{label}, label 2"), control=True, line=110))
    for note in notes:
        print(note, flush=True)
    return {"points": points, "notes": notes,
            "finding": "the retired kernels' time against aiter v0.1.29's tuned bf16 GEMM at three m each"}

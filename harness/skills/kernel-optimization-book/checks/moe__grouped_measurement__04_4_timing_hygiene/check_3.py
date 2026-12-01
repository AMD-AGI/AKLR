"""moe/grouped_measurement.md §4 Timing hygiene, line 121 (unmarked):
"Version A/B in one process (../gemm/measurement.md §1): load the old kernel as its own module, so a cache keyed
on names cannot hand both arms one compiled kernel. Bit-identical outputs with a ratio of ~1.0 mean 'suspect one
binary served both arms', not 'no effect'."

Two arms that differ in one knob and share every function name: the delivered FlyDSL bf16 GEMM (N 1024, K 7168)
with its own configuration ('ring, 4 waves split K') and a copy whose m=4 and m=64 entries use 2 waves ('ring,
2 waves split K'); fewer K splits fold in another order, so the outputs differ in bits if two binaries run.
In one process:
  1. both loaded from their own folders (kb.load_dir: one module each): do the outputs differ, and the times?
  2. the hazard the statement names: the variant written over the first arm's folder in place and loaded again
     in the same process, under a new module name, after the first was compiled and run: does the second load
     run the new source, or the binary of the first (a cache keyed on names or on the file path)?
  3. control: the unchanged source loaded twice, from two folders: bit-identical, ratio 1.
Placed at m = 4 and m = 64; m = 16 (same configuration in both) is the control place.
"""
import shutil
import sys; sys.path.insert(0, "/exp")
import tempfile
from pathlib import Path

import kbcheck as kb
import torch

META = {"order": "moe__grouped_measurement__04_4_timing_hygiene", "page": "moe/grouped_measurement.md",
        "statements": [121]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def outputs(task, run, call):
    out = call["out"]
    out.zero_()
    run(**call)
    torch.cuda.synchronize()
    return out.clone()


def run():
    points = []
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 4}, {"m": 16}, {"m": 64}]))
    w4 = kb.load_dir(HERE / "ring_w4")
    w2 = kb.load_dir(HERE / "ring_w2")
    w4_again = kb.load_dir(shutil.copytree(HERE / "ring_w4", Path(tempfile.mkdtemp()) / "k"))
    # the hazard: one folder, first the 4-wave source compiled and run, then the 2-wave source written over it
    edited = Path(tempfile.mkdtemp()) / "k"
    shutil.copytree(HERE / "ring_w4", edited)
    first = kb.load_dir(edited)
    calls = {case: task.kernel_call(case) for case in task.cases}
    first_out = {case: outputs(task, first.run, calls[case]) for case in task.cases}
    shutil.copy(HERE / "ring_w2" / "kernel.py", edited / "kernel.py")
    second = kb.load_dir(edited)
    finding = []
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m}
        for label, mod in (("w4", w4), ("w2", w2), ("w4_again", w4_again), ("second", second)):
            print(case, label, kb.accuracy(task, mod.run, case), flush=True)
        call = calls[case]
        o4, o2, o4b = outputs(task, w4.run, call), outputs(task, w2.run, call), outputs(task, w4_again.run, call)
        o_second = outputs(task, second.run, call)
        differs = int((o4 != o2).sum().item())
        second_is_w2 = bool(torch.equal(o_second, o2))
        second_is_w4 = bool(torch.equal(o_second, first_out[case]))
        print(case, "elements differing w4 vs w2:", differs, "w4 vs w4 again:", int((o4 != o4b).sum().item()),
              "in-place reload equals w2:", second_is_w2, "equals the first build:", second_is_w4, flush=True)
        points.append(kb.value(dict(place, read="elements differing, 4-wave vs 2-wave modules"), [float(differs)],
                               what="output elements that differ between the two arms", unit="count", line=121))
        points.append(kb.value(dict(place, read="in-place edit reload ran the new source"),
                               [1.0 if second_is_w2 and not (second_is_w4 and differs) else 0.0],
                               what="1 if the module loaded after the in-place edit gives the edited kernel's bits",
                               unit="count", line=121))
        times = kb.time_kernels(task, case, {"w4": w4.run, "w2": w2.run, "w4_again": w4_again.run})
        claim = None  # the statement predicts no time relation between the two arms
        points.append(kb.point(place, times["w4"], times["w2"],
                               labels=("ring, 4 waves split K", "ring, 2 waves split K" if m != 16 else
                                       "ring, 2-wave copy (same config at m=16)"), claim=claim, line=121))
        points.append(kb.point(place, times["w4"], times["w4_again"],
                               labels=("ring, 4 waves split K", "same source, second folder"), control=True,
                               claim="tie", line=121))
        finding.append(f"m={m}: {differs} elements differ, in-place reload ran new source={second_is_w2}")
    return {"points": points, "finding": "; ".join(finding)}

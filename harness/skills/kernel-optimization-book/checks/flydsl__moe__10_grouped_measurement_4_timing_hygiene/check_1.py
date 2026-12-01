"""flydsl/moe.md line 200, § grouped_measurement §4 Timing hygiene, evidence E4:

"In an in-process A/B, load each version as its own module. FlyDSL's cache key hashes the launcher's source, the
kernels it reaches and plain helpers from its own directory, not plain helpers read as globals from another directory
or non-scalar closure values, but it records the module names of the globals the launcher reads: two versions that
differ only in such a helper share one key and one binary when both load under the same module names, as on a reload
or with two processes or worktrees sharing a cache directory (field, E4). Versions that differ only in a non-scalar
closure value also get one key."

E4 [2026-11, gfx950, FlyDSL 0.3.2, N=1 per loading form, disk cache on]: int32 element-wise @flyc.jit kernel, helper
read as a global from another directory; same module names -> the second version returned the first's result on 2048
of 2048 elements; a distinct kernel or helper module name -> its own binary.

This check rebuilds E4's experiment (elem/: kernel source byte-identical across versions, helper v1 = x+1, v2 = x+2 in
another directory under the same module name kb10_helper; v2alias = v2 under module kb10_helper_v2) on the installed
FlyDSL, every loading form in fresh processes on a fresh disk cache directory, through FlyDSL's own launch path ("own")
and through AKLR's launch cache ("aklr", kb.load_dir: how AKLR serves a FlyDSL kernel). A value point counts the
elements of version 2's call that returned version 1's result (of 2048). One timing control (the kernel under two
labels) gives the ruler's floor, as every check carries one."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__moe__10_grouped_measurement_4_timing_hygiene", "page": "flydsl/moe.md", "statements": [200]}
HERE = Path(__file__).resolve().parent
PROBE = HERE / "elem" / "probe.py"
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"  # its clock only

# (form, processes: [(scenario, arg)], stale elements the statement predicts (2048: version 1's binary, 0: its own;
#  None: the statement says nothing), whether E4 measured this form)
FORMS = [
    ("two processes, shared cache, same kernel+helper module names", [("helper", "v1"), ("helper", "v2")], 2048, True),
    ("reload in one process, same module names", [("reload", "-")], 2048, True),
    ("two processes, shared cache, distinct helper module name", [("helper", "v1"), ("helper", "v2alias")], 0, True),
    ("two processes, shared cache, distinct kernel module name", [("helper", "v1"), ("helper", "b:v2")], 0, True),
    ("two processes, shared cache, closure dict d=1 then d=2", [("dict_proc", "1"), ("dict_proc", "2")], 2048, False),
    ("one process, two launchers, closure dict d=1 then d=2", [("dict_two", "-")], 2048, False),
    ("one process, two launchers, closure int 1 then 2", [("int_two", "-")], 0, False),
    ("one launcher, kernel module global rebound to helper v2 after first call", [("patch", "-")], None, False),
    ("one launcher, closure dict changed in place after first call", [("dict_mutate", "-")], None, False),
]


def probe(scenario, arg, path, cache):
    env = {**os.environ, "FLYDSL_RUNTIME_CACHE_DIR": cache}
    out = subprocess.run([sys.executable, str(PROBE), scenario, arg, path], env=env, capture_output=True, text=True,
                         timeout=600)
    for line in out.stdout.splitlines():
        if line.startswith("PROBE "):
            return json.loads(line[6:])
    raise RuntimeError(f"probe {scenario} {arg} {path} failed: {out.stderr[-1500:]}")


def run():
    points, notes = [], []
    import flydsl

    for path in ("own", "aklr"):
        for form, procs, claimed, original in FORMS:
            cache = tempfile.mkdtemp(prefix="kb10_cache_")
            calls = []
            for scenario, arg in procs:
                calls += probe(scenario, arg, path, cache)
            first, last = calls[0], calls[-1]
            assert first["v1"] == 2048, (form, path, calls)  # version 1 is right everywhere
            entries = len(list(Path(cache).rglob("*.pkl")))
            place = {"op": "flydsl_jit_cache", "flydsl": flydsl.__version__, "launch_path": path, "form": form}
            points.append(kb.value(place, [float(last["v1"])], what="elements of version 2's call returning "
                                   "version 1's result (of 2048)", unit="elements", claimed=claimed or None, statement_says=claimed,
                                   original=original and path == "own", line=200, v2_correct=last["v2"],
                                   disk_entries=entries))
            notes.append(f"{path}/{form}: stale {last['v1']}, right {last['v2']}, disk entries {entries}")

    # the ruler's floor: the element-wise kernel (helper v1) under two labels
    sys.path.insert(0, str(HERE / "elem" / "v1"))
    mod = kb.load_dir(HERE / "elem" / "kern", entry="elem.py")
    import flydsl.expr as fx
    import torch

    x = torch.arange(2048, dtype=torch.int32, device="cuda")
    y = torch.empty_like(x)
    fn = lambda: mod.launch(x, y, fx.Stream(torch.cuda.current_stream()))  # noqa: E731
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    times = kb.time_arms(task, {"elem int32 x+1 (copy 1)": fn, "elem int32 x+1 (copy 2)": fn})
    points.append(kb.point({"op": "flydsl_jit_cache", "kernel": "elem int32 2048"}, times["elem int32 x+1 (copy 1)"],
                           times["elem int32 x+1 (copy 2)"], labels=("elem int32 x+1 (copy 1)",
                                                                     "elem int32 x+1 (copy 2)"),
                           control=True, line=200))
    stale = [n for n in notes if not n.split("stale ")[1].startswith("0,")]
    return {"points": points, "notes": notes,
            "finding": "FlyDSL " + flydsl.__version__ + ": version 2 stale only in " + (" | ".join(stale) or "none")}

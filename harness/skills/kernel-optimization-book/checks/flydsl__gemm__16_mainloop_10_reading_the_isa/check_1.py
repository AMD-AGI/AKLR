"""flydsl/gemm.md, mainloop §10 Reading the ISA, line 228 (unmarked, no evidence ids):

  "`FLYDSL_DUMP_IR=1` writes every pass to `<FLYDSL_DUMP_DIR or ~/.flydsl/debug>/<kernel>/`. It skips the
   disk-cache lookup, so the dump reflects the current source. Do not time a run with it on.
   `ARCH=gfx950 COMPILE_ONLY=1` compiles without launching."

Tested on the delivered bf16 FlyDSL GEMM n=1024 k=7168 (skw_kernel_0), m=16, each tool fact in a fresh child
process (probe.py) with its own FLYDSL_RUNTIME_CACHE_DIR:
  - dump with FLYDSL_DUMP_DIR set, and with it unset under a scratch HOME: count of stage files in <dir>/<kernel>/
  - dump after a plain run has filled the disk cache: the stages are still written (the lookup is skipped)
  - COMPILE_ONLY=1 with ARCH=gfx950, COMPILE_ONLY=1 alone, FLYDSL_COMPILE_ONLY=1: did the output get written
  - first-call wall time, warm disk cache, dump on vs off (what "do not time" costs a wall-clock ruler)
and in this process, on kbcheck's ruler: the kernel compiled with FLYDSL_DUMP_IR=1 against the one compiled
without it (does the dump change the binary's time), with a control.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__16_mainloop_10_reading_the_isa", "page": "flydsl/gemm.md", "statements": [228]}

HERE = Path(__file__).resolve().parent
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
LINE = 228


def probe(env_extra, dump_root, cache_root):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("FLYDSL_") and k not in ("COMPILE_ONLY", "ARCH")}
    env.update(env_extra)
    out = subprocess.run([sys.executable, str(HERE / "probe.py"), IMPL, str(dump_root), str(cache_root)],
                         env=env, capture_output=True, text=True, timeout=600)
    lines = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not lines:
        raise RuntimeError(f"probe failed: {out.stderr[-2000:]}")
    return json.loads(lines[-1])


def place_of(m):
    return {"op": "gemm", "n": 1024, "k": 7168, "m": m, "kernel": "flydsl skw_kernel_0"}


def run():
    points = []
    facts = {}
    scratch = Path(tempfile.mkdtemp(prefix="kb_dumpir_"))
    base = {"op": "gemm", "n": 1024, "k": 7168, "m": 16, "kernel": "flydsl skw_kernel_0"}

    # 1. FLYDSL_DUMP_DIR set: stages under <dir>/<kernel>/
    cache = scratch / "cache_a"
    r = probe({"FLYDSL_RUNTIME_CACHE_DIR": str(cache), "FLYDSL_DUMP_IR": "1",
               "FLYDSL_DUMP_DIR": str(scratch / "dump_a")}, scratch / "dump_a", cache)
    stages = [f for f in r["dump_files"] if f.startswith("skw_kernel_0/")]
    facts["dump_dir_stages"] = len(stages)
    facts["has_final_isa"] = any(f.endswith("final_isa.s") for f in stages)
    points.append(kb.value({**base, "probe": "FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<d>"}, [float(len(stages))],
                           what="stage files in <d>/<kernel>/", unit="files", line=LINE))

    # 2. FLYDSL_DUMP_DIR unset: default ~/.flydsl/debug (scratch HOME)
    home = scratch / "home"
    home.mkdir()
    cache = scratch / "cache_b"
    r = probe({"HOME": str(home), "FLYDSL_RUNTIME_CACHE_DIR": str(cache), "FLYDSL_DUMP_IR": "1"},
              home / ".flydsl" / "debug", cache)
    stages = [f for f in r["dump_files"] if f.startswith("skw_kernel_0/")]
    facts["default_dir_stages"] = len(stages)
    points.append(kb.value({**base, "probe": "FLYDSL_DUMP_IR=1, no FLYDSL_DUMP_DIR"}, [float(len(stages))],
                           what="stage files in ~/.flydsl/debug/<kernel>/", unit="files", line=LINE))

    # 3. warm disk cache, then dump: is the lookup skipped (stages still written)? first-call wall time on/off
    cache = scratch / "cache_c"
    cold = probe({"FLYDSL_RUNTIME_CACHE_DIR": str(cache)}, scratch / "none", cache)
    warm_plain, warm_dump = [], []
    dumped_on_warm = []
    for i in range(3):
        warm_plain.append(probe({"FLYDSL_RUNTIME_CACHE_DIR": str(cache)}, scratch / "none", cache)["first_call_s"])
        d = scratch / f"dump_c{i}"
        r = probe({"FLYDSL_RUNTIME_CACHE_DIR": str(cache), "FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": str(d)},
                  d, cache)
        warm_dump.append(r["first_call_s"])
        dumped_on_warm.append(len([f for f in r["dump_files"] if f.startswith("skw_kernel_0/")]))
    facts["cache_files_after_cold"] = len(cold["cache_files"])
    facts["stages_written_with_warm_cache"] = dumped_on_warm
    points.append(kb.value({**base, "probe": "FLYDSL_DUMP_IR=1 after the disk cache is warm"},
                           [float(x) for x in dumped_on_warm], what="stage files written (0 = cache was used)",
                           unit="files", line=LINE))
    points.append(kb.value({**base, "probe": "first call, warm disk cache, dump off"}, [x * 1e3 for x in warm_plain],
                           what="first-call wall time", unit="ms", line=LINE))
    points.append(kb.value({**base, "probe": "first call, warm disk cache, FLYDSL_DUMP_IR=1"},
                           [x * 1e3 for x in warm_dump], what="first-call wall time", unit="ms", line=LINE))

    # 4. COMPILE_ONLY: launched or not, artifact written or not
    for label, extra in (("ARCH=gfx950 COMPILE_ONLY=1", {"ARCH": "gfx950", "COMPILE_ONLY": "1"}),
                         ("COMPILE_ONLY=1", {"COMPILE_ONLY": "1"}),
                         ("FLYDSL_COMPILE_ONLY=1", {"FLYDSL_COMPILE_ONLY": "1"})):
        cache = scratch / ("cache_" + label.replace(" ", "_").replace("=", ""))
        r = probe({"FLYDSL_RUNTIME_CACHE_DIR": str(cache), **extra}, scratch / "none", cache)
        facts[label] = {"launched": r["launched"], "cache_pkl": sum(f.endswith(".pkl") for f in r["cache_files"])}
        points.append(kb.value({**base, "probe": label}, [1.0 if r["launched"] else 0.0],
                               what="kernel launched (1) or not (0)", unit="flag", line=LINE))
        points.append(kb.value({**base, "probe": label + ", artifacts"}, [float(facts[label]["cache_pkl"])],
                               what="compiled artifacts written to the disk cache", unit="files", line=LINE))

    # 5. kernel time on kbcheck's ruler: built with the dump on vs off
    task = kb.Task(kb.schema_text(IMPL, axes={"n": 1024, "k": 7168}, workloads=[{"m": 16}, {"m": 128}]))
    plain = kb.load_dir(kb.unpack_impl(IMPL, scratch / "arm_plain"))
    dumped = kb.load_dir(kb.unpack_impl(IMPL, scratch / "arm_dump"))
    for case in task.cases:
        m = int(case.split("=")[1])
        call = task.kernel_call(case)
        plain.run(**call)
        os.environ["FLYDSL_DUMP_IR"] = "1"
        os.environ["FLYDSL_DUMP_DIR"] = str(scratch / f"dump_inproc_{m}")
        try:
            dumped.run(**call)
        finally:
            os.environ.pop("FLYDSL_DUMP_IR", None)
            os.environ.pop("FLYDSL_DUMP_DIR", None)
        facts[f"inproc_dump_written_m{m}"] = (scratch / f"dump_inproc_{m}").exists()
        # the variable set after the kernel already launched in this process: is anything dumped?
        late = scratch / f"dump_late_{m}"
        os.environ["FLYDSL_DUMP_IR"] = "1"
        os.environ["FLYDSL_DUMP_DIR"] = str(late)
        try:
            plain.run(**call)
        finally:
            os.environ.pop("FLYDSL_DUMP_IR", None)
            os.environ.pop("FLYDSL_DUMP_DIR", None)
        n_late = sum(1 for p in late.rglob("*") if p.is_file()) if late.exists() else 0
        points.append(kb.value({**place_of(m), "probe": "FLYDSL_DUMP_IR=1 set after the first launch in-process"},
                               [float(n_late)], what="stage files written", unit="files", line=LINE))
        for label, k in (("plain", plain), ("dumped", dumped)):
            acc = kb.accuracy(task, k.run, case)
            facts[f"snr_{label}_m{m}"] = {o: v.get("snr_db") for o, v in acc.items()} if isinstance(acc, dict) else acc
        times = kb.time_kernels(task, case, {"built with FLYDSL_DUMP_IR=1": dumped.run,
                                             "built plain": plain.run, "built plain (again)": plain.run})
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m}
        points.append(kb.point(place, times["built with FLYDSL_DUMP_IR=1"], times["built plain"],
                               labels=("built with FLYDSL_DUMP_IR=1", "built plain"), claim=None,
                               original=False, line=LINE))
        if m == 16:
            points.append(kb.point(place, times["built plain (again)"], times["built plain"],
                                   labels=("built plain (again)", "built plain"), control=True, line=LINE))

    return {"points": points, "facts": facts,
            "finding": "dump writes every stage to <dir>/<kernel>/ (default ~/.flydsl/debug), still dumps with a "
                       "warm disk cache, adds first-call wall time; COMPILE_ONLY=1 (not FLYDSL_COMPILE_ONLY) "
                       "skips the launch; see the points for whether the dump-built kernel times differently"}

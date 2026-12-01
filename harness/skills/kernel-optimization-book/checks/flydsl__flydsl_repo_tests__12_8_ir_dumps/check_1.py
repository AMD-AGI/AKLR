"""flydsl/flydsl_repo_tests.md, section 8 "IR dumps", line 261 (unmarked, no evidence):
"`bash scripts/dumpir.sh python3 <script.py> [args]` runs the command from the repository root with
`FLYDSL_DUMP_IR=1` and `FLYDSL_DUMP_DIR` defaulting to `/tmp/flydsl_dump_ir` (`~/.flydsl/debug` without the
script). Each kernel gets a subdirectory of numbered stages, `NN_<stage>.mlir` through `NN_final_isa.s`. [...]
Do not time a run with the dump on."

What is measured here (scripts/dumpir.sh itself is in no repository on this machine):
- the default FLYDSL_DUMP_DIR of the installed flydsl (read from flydsl.utils.env);
- the layout a delivered FlyDSL GEMM's compile writes with FLYDSL_DUMP_IR=1 (count of NN_*.mlir stages, the
  last file, one subdirectory per kernel);
- the kernel time (AKLR ruler: CUDA graph, cache flushed) of the same delivered kernel compiled with the dump on
  against compiled with the dump off, each in its own fresh FlyDSL cache directory;
- the host time of the first (compiling) call with the dump on and off (time.perf_counter around the first call,
  a host-side compile time, not a GPU reading).
"""
import os, sys, tempfile, time, re
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__flydsl_repo_tests__12_8_ir_dumps", "page": "flydsl/flydsl_repo_tests.md",
        "statements": [261]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MS = [1, 8, 64, 128]   # m=1: dot GEMV kernel; 8, 64, 128: split-K workgroup kernel (other m fall back to torch)


def _first_calls(task, kernel, env):
    """First call of each case under env (this compiles); host seconds per case."""
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        out = {}
        for case in task.cases:
            t0 = time.perf_counter()
            acc = kb.accuracy(task, kernel.run, case)
            out[case] = (time.perf_counter() - t0, acc)
        return out
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def run():
    from flydsl.utils.env import DebugEnvManager
    points, notes = [], []
    saved = os.environ.pop("FLYDSL_DUMP_DIR", None)
    default_dir = DebugEnvManager().dump_dir if not isinstance(DebugEnvManager.dump_dir, str) else DebugEnvManager.dump_dir
    if saved is not None:
        os.environ["FLYDSL_DUMP_DIR"] = saved
    notes.append(f"default dump dir {default_dir}; ~/.flydsl/debug={str(Path.home() / '.flydsl' / 'debug')}")

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": m} for m in MS]))
    scratch = Path(tempfile.mkdtemp(prefix="kb_dumpir_"))
    dump_dir = scratch / "dump"
    warm = kb.load_dir(kb.unpack_impl(TEMPLATE, scratch / "src_warm"))   # pays the process's first-call costs
    _first_calls(task, warm, {"FLYDSL_RUNTIME_CACHE_DIR": str(scratch / "cache_warm"), "FLYDSL_DUMP_IR": "0"})
    off = kb.load_dir(kb.unpack_impl(TEMPLATE, scratch / "src_off"))  # own module: own JitFunction, own caches
    off_first = _first_calls(task, off, {"FLYDSL_RUNTIME_CACHE_DIR": str(scratch / "cache_off"),
                                         "FLYDSL_DUMP_IR": "0"})
    on = kb.load_dir(kb.unpack_impl(TEMPLATE, scratch / "src_on"))
    on_first = _first_calls(task, on, {"FLYDSL_RUNTIME_CACHE_DIR": str(scratch / "cache_on"),
                                       "FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": str(dump_dir)})

    subdirs = sorted(p for p in dump_dir.iterdir() if p.is_dir()) if dump_dir.exists() else []
    stage_counts = []
    for d in subdirs:
        files = sorted(f.name for f in d.iterdir())
        mlir = [f for f in files if re.match(r"\d\d_.*\.mlir$", f)]
        stage_counts.append(len(mlir))
        notes.append(f"{d.name}: {len(files)} files, first {files[:1]}, last {files[-1:]}, "
                     f"final_isa={'yes' if any(f.endswith('_final_isa.s') for f in files) else 'no'}")
    place0 = {"op": "gemm", "n": 1024, "k": 7168, "m": MS[0]}
    case0 = kb.case_id({"m": MS[0]})
    points.append(kb.value(place0 | {"what": "dump subdirectories"}, kb._at_case([float(len(subdirs))], case0),
                           what="kernel subdirectories written under FLYDSL_DUMP_DIR", unit="count", line=261))
    # 4 specializations compiled (m=1 GEMV, m=8/64/128 split-K): the subdirectory is the kernel's name, so the
    # three split-K specializations, all named skw_kernel_0, write into one subdirectory and the last one stays
    points.append(kb.value(place0 | {"what": "specializations compiled with dump on"},
                           kb._at_case([float(len(MS))], case0), what="specializations compiled", unit="count",
                           line=261))
    if stage_counts:
        points.append(kb.value(place0 | {"what": "mlir stages"}, kb._at_case([float(max(stage_counts))], case0),
                               what="NN_<stage>.mlir files per kernel subdirectory", unit="count", line=261))

    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": m}
        snr_on = min(v.get("snr_db", -1) for v in on_first[case][1].values())
        snr_off = min(v.get("snr_db", -1) for v in off_first[case][1].values())
        notes.append(f"{case}: snr off {snr_off:.1f} dB, on {snr_on:.1f} dB; first call host s off "
                     f"{off_first[case][0]:.2f}, on {on_first[case][0]:.2f}")
        points.append(kb.value(place | {"what": "first call host time, dump off"},
                               kb._at_case([off_first[case][0] * 1e6], case),
                               what="host time of the first (compiling) call, dump off", line=261))
        points.append(kb.value(place | {"what": "first call host time, dump on"},
                               kb._at_case([on_first[case][0] * 1e6], case),
                               what="host time of the first (compiling) call, dump on", line=261))
        times = kb.time_kernels(task, case, {"off": off.run, "on": on.run, "off2": off.run})
        points.append(kb.point(place, times["off"], times["on"],
                               labels=("delivered bf16 GEMV / split-K-workgroup GEMM, compiled with dump off",
                                       "same kernel, compiled with FLYDSL_DUMP_IR=1"),
                               claim=None, original=False, line=261))
        if m == MS[0]:
            points.append(kb.point(place, times["off"], times["off2"],
                                   labels=("dump off", "dump off (same arm)"), control=True, line=261))
    return {"points": points, "finding": " | ".join(notes)}

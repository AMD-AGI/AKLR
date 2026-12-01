"""flydsl/gemm.md line 534, measurement §6 Apparatus traps, evidence E7:
"Do not time with `FLYDSL_DUMP_IR=1` (it skips the disk-cache lookup, so the first call in a process recompiles,
`jit_function.py:1414`; on an attention kernel, an arm's first read under `FLYDSL_DUMP_IR=1` with a single rep was
+15% on a ±0.2% ruler (field, E7); a single rep is reason enough to distrust a first read)."

Arms, in one process, on the same tensors: the delivered kernel loaded twice from its own sources (two packages,
so two JIT functions and two launch caches). "dump IR on" makes its first call (the build) with FLYDSL_DUMP_IR=1
and FLYDSL_DUMP_DIR set to a temp folder (the dump files are checked to exist), then the variable is removed;
"dump IR off" is built normally (disk cache). Both are then read on kbcheck's graph ruler.
Also read per arm: the first graph reading right after the build (kbcheck's own graph_reading, under its card and
quiet) against the median of the 16 paired rounds, and the host wall time of the build call (perf_counter, no GPU
timing) to show the recompile.
"""
import os
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__47_measurement_6_apparatus_traps", "page": "flydsl/gemm.md", "statements": [534]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
SMLA = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_lse_sparse_lens_extra_extra_idx_extra_"
        "lens_sinks_kv_cache_float8_e4m3fn_extra_kv_cache_float8_e4m3fn_padded_pages_query_length1_n_heads64_page_"
        "size256_n_indices128_extra_page_size2_n_extra_indices8256/09f5a6dd679e5878.json")

PLACES = [
    ("gemm", GEMM, {"n": 1024, "k": 7168}, [{"m": 1}, {"m": 128}]),
    ("gemm", GEMM, {"n": 1024, "k": 7168}, [{"m": 32}]),
    ("mla_sparse_decode", SMLA, None, [{"batch": 1, "n_pages": 11167, "n_extra_pages": 111670},
                                       {"batch": 64, "n_pages": 11167, "n_extra_pages": 111670}]),
]


SCALARS = {"sm_scale": 0.04419417306780815, "kv_scale": 1.0}  # the sparse-MLA template's workload scalars


def schema(template, axes, workloads):
    """kb.schema_text, keeping the workloads' scalars (the sparse-MLA kernel and baseline need sm_scale)."""
    if axes is not None:
        return kb.schema_text(template, axes=axes, workloads=workloads)
    import json
    raw = json.loads(Path(template).read_text())
    raw["workloads"] = [{"axes": dict(w), "scalars": dict(SCALARS)} for w in workloads]
    raw["kernel"] = {"language": "flydsl", "targets": raw["kernel"]["targets"], "entry_point": "kernel.py::run",
                     "sources": []}
    contract = kb.registry().for_schema_json(raw)
    point = contract.point_from_json(raw, raw["workloads"][0]["axes"])
    return contract.narrow(point, workloads=raw["workloads"], kernel=raw["kernel"]).schema_text()


def build(task, case, template, dump):
    folder = kb.unpack_impl(template)
    kernel = kb.load_dir(folder)
    call = task.kernel_call(case)
    dump_dir = Path(tempfile.mkdtemp(prefix="kbdump_"))
    if dump:
        os.environ["FLYDSL_DUMP_IR"] = "1"
        os.environ["FLYDSL_DUMP_DIR"] = str(dump_dir)
    try:
        with kb.card():
            start = time.perf_counter()
            kernel.run(**call)
            task.clock().synchronize()
            seconds = time.perf_counter() - start
            with kb.quiet():
                first = task.clock().graph_reading(lambda: kernel.run(**call)) * 1000.0
    finally:
        os.environ.pop("FLYDSL_DUMP_IR", None)
        os.environ.pop("FLYDSL_DUMP_DIR", None)
    dumped = sum(1 for p in dump_dir.rglob("*") if p.is_file())
    shutil.rmtree(dump_dir, ignore_errors=True)
    print(f"[check] built {case} dump={dump} files={dumped} {seconds:.2f}s", file=sys.stderr, flush=True)
    if dump and dumped == 0:
        raise RuntimeError(f"FLYDSL_DUMP_IR=1 wrote no dump at {case}: the dump arm was not built under it")
    return kernel, seconds, first, dumped


def run():
    points, notes = [], []
    control_done = False
    built = 0
    for op, template, axes, workloads in PLACES:
        task = kb.Task(schema(template, axes, workloads))
        for case in task.cases:
            place = {"op": op, **(axes or {}), **{k: int(v) for k, v in kb._case_axes(case).items()}}
            # the arm built first takes the process's (or the op's) first graph reading: alternate which one
            built += 1
            if built % 2 == 1:
                on, on_s, on_first, files = build(task, case, template, dump=True)
                off, off_s, off_first, _ = build(task, case, template, dump=False)
            else:
                off, off_s, off_first, _ = build(task, case, template, dump=False)
                on, on_s, on_first, files = build(task, case, template, dump=True)
            for label, k in (("dump IR on", on), ("dump IR off", off)):
                acc = kb.accuracy(task, k.run, case)
                notes.append(f"{case} {label} {acc}")
            arms = {"dump IR on": on.run, "dump IR off": off.run}
            if not control_done:
                arms["dump IR off (again)"] = off.run
            t = kb.time_kernels(task, case, arms)
            points.append(kb.point(place, t["dump IR on"], t["dump IR off"],
                                   labels=("built under FLYDSL_DUMP_IR=1", "built normally (disk cache)"),
                                   claim="b", line=534))
            if not control_done:
                points.append(kb.point(place, t["dump IR off"], t["dump IR off (again)"],
                                       labels=("built normally", "built normally, same arm"), control=True, line=534))
                control_done = True
            for label, first, rounds in (("dump IR on", on_first, t["dump IR on"]),
                                         ("dump IR off", off_first, t["dump IR off"])):
                med = statistics.median(rounds)
                points.append(kb.value({**place, "arm": label}, [first / med],
                                       what=f"first graph reading after build / median of 16 rounds ({label})",
                                       unit="x", line=534))
            points.append(kb.value({**place, "arm": "dump IR on"}, [on_s], what="host seconds of the build call, dump on",
                                   unit="s", line=534))
            points.append(kb.value({**place, "arm": "dump IR off"}, [off_s], what="host seconds of the build call, dump off",
                                   unit="s", line=534))
            notes.append(f"{case}: build {on_s:.2f}s dump on ({files} files) vs {off_s:.2f}s off; first/median "
                         f"on {on_first / statistics.median(t['dump IR on']):.3f} off "
                         f"{off_first / statistics.median(t['dump IR off']):.3f}")
    print("\n".join(notes))
    return {"points": points, "finding": "kernel time of an arm built under FLYDSL_DUMP_IR=1 against the same "
            "kernel built normally, on the graph ruler, plus first-reading and build-time values; " + "; ".join(
                n for n in notes if "build" in n)}

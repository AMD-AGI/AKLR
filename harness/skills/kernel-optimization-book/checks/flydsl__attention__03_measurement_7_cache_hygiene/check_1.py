"""flydsl/attention.md line 100, measurement §7 Cache hygiene:
"- Do not time with `FLYDSL_DUMP_IR=1` (`gemm.md` § measurement §6)."  (unmarked; gemm.md § mainloop §10 gives the
reason: FLYDSL_DUMP_IR=1 "skips the disk-cache lookup, so the dump reflects the current source. Do not time a run
with it on.")

What is measured: the same delivered FlyDSL kernel built twice in one process from two fresh packages (two
JitFunction objects, no shared in-memory cache), once with FLYDSL_DUMP_IR=1 set for every first call of a
specialization (so that specialization is compiled through the dump path) and once without.
  1. kernel time on AKLR's ruler (graph replay, cache flushed), both arms on the same tensors: does the dump-path
     binary run slower or faster?
  2. host time of the first call of a specialization (time.perf_counter around call + synchronize; a host-side
     ruler built here, not a GPU timing): what a wall-clock timing that includes the first call would see, for
     three builds: default (disk cache allowed), an empty disk cache (FLYDSL_RUNTIME_CACHE_DIR=<new dir>), and
     FLYDSL_DUMP_IR=1 (which skips the disk cache and writes every pass).
Places: an MLA decode kernel (paged fp8 KV, the attention page's op) at batch 8 and 112, and a FlyDSL GEMM
(n=1024, k=7168) at m=1 and m=128.
"""
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__attention__03_measurement_7_cache_hygiene", "page": "flydsl/attention.md",
        "statements": [100]}

MLA = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
       "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = [("mla", MLA, {"batch"}, [8, 112]), ("gemm", GEMM, {"m"}, [1, 128])]


def _first_call(task, run, case, env=None):
    """Host seconds of the first call of this specialization, under the environment ``env`` adds."""
    import torch
    env = env or {}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        call = task.kernel_call(case)
        with kb.card():
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            run(**call)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return seconds


def run():
    points = []
    notes = []
    for op, template, axis_names, values in PLACES:
        task = kb.Task.of_file(template)
        chosen = [c for c in task.cases if int(kb._case_axes(c)[next(iter(axis_names))]) in values]
        src = kb.unpack_impl(template)
        plain = kb.load_dir(src)
        dumped = kb.load_dir(src)          # a second package over the same source: its own JitFunctions
        cold = kb.load_dir(src)            # a third, compiled against an empty disk cache, no dump
        dump_root = Path(tempfile.mkdtemp(prefix="kb_dumpir_"))
        dump_env = {"FLYDSL_DUMP_IR": "1", "FLYDSL_DUMP_DIR": str(dump_root)}
        for case in chosen:
            axes = {k: int(v) for k, v in kb._case_axes(case).items()}
            place = {"op": op, **axes}
            t_plain = _first_call(task, plain.run, case)
            t_cold = _first_call(task, cold.run, case,
                                 env={"FLYDSL_RUNTIME_CACHE_DIR": tempfile.mkdtemp(prefix="kb_coldcache_")})
            t_dump = _first_call(task, dumped.run, case, env=dump_env)
            n_dumped = sum(1 for _ in dump_root.rglob("*") if _.is_file())
            acc_p = kb.accuracy(task, plain.run, case)
            acc_d = kb.accuracy(task, dumped.run, case)
            snr = lambda a: min(v.get("snr_db", -1e9) for v in a.values())
            if snr(acc_d) < snr(acc_p) - 1.0 or snr(acc_p) < 20:
                raise RuntimeError(f"{op} {case}: accuracy plain {acc_p} dump {acc_d}")
            notes.append(f"{op} {case}: first call {t_plain:.2f} s plain, {t_cold:.2f} s cold disk cache, {t_dump:.2f} s DUMP_IR "
                         f"({n_dumped} dump files so far), SNR {snr(acc_p):.1f}/{snr(acc_d):.1f} dB")
            points.append(kb.value({**place, "arm": "first call, no dump (disk cache allowed)"}, [t_plain],
                                   what="host seconds of the first call (compile or disk-cache load + launch)",
                                   unit="s", line=100))
            points.append(kb.value({**place, "arm": "first call, no dump, empty disk cache"}, [t_cold],
                                   what="host seconds of the first call (compile + launch)", unit="s", line=100))
            points.append(kb.value({**place, "arm": "first call, FLYDSL_DUMP_IR=1"}, [t_dump],
                                   what="host seconds of the first call (compile + dump + launch)",
                                   unit="s", line=100))
            times = kb.time_kernels(task, case, {"built without dump": plain.run,
                                                 "built under FLYDSL_DUMP_IR=1": dumped.run,
                                                 "built without dump (again)": plain.run})
            points.append(kb.point(place, times["built without dump"], times["built under FLYDSL_DUMP_IR=1"],
                                   labels=("built without dump", "built under FLYDSL_DUMP_IR=1"),
                                   claim="a", original=(op == "mla" and case == chosen[0]), line=100))
            if case == chosen[0]:
                points.append(kb.point(place, times["built without dump"], times["built without dump (again)"],
                                       labels=("built without dump", "built without dump (again)"),
                                       control=True, line=100))
    return {"points": points, "finding": "; ".join(notes)}

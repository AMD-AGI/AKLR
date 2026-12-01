"""pitfalls/measured_a_different_build.md, section "How to detect", line 73 (no evidence cited):
"Read back the binary. Take the kernel names from a kernel trace of the timed run (...) and compare them with an
ISA dump of the source you meant (`FLYDSL_DUMP_IR=1`, which skips the disk cache, ...) made in a separate run: do
not time with the dump on (...). A compile-time switch that shows in the kernel name makes the arms tell apart in
a trace (...). Break the kernel on purpose once (...)."

Measured on the delivered FlyDSL GEMM gemm_n1024_k7168 (339a1e8f35d37e20: dot GEMV at m<=2, split-K-over-waves
MFMA tile 'skw' with a per-m config table at m>=4), FlyDSL as installed here:
  1. FLYDSL_DUMP_IR=1 with a primed disk cache: does it compile again (dump written) and leave the cache alone?
  2. Do the configs of one delivered builder show in kernel names (one dump folder per build)?
  3. Break on purpose: an in-place edit (output x2) of a copy whose build is already in the disk cache: does the
     wrong result show (the cache saw the edit)?
  4. "do not time with the dump on": a binary compiled with FLYDSL_DUMP_IR=1 against one compiled without, timed
     on the kbcheck ruler (graph replay, flushed cache) with the dump variable set during the readings.
Probes 1-3 run in fresh subprocesses (probe.py beside this file); they launch kernels but take no timed readings.
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__measured_a_different_build__02_how_to_detect",
        "page": "pitfalls/measured_a_different_build.md", "statements": [73]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MIN_SNR = 40.0   # the delivered kernel reads 47.7-49.0 dB against the baseline at m=4..128


def probe(cache, dump, src, ms):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLYDSL_DUMP")}
    env["FLYDSL_RUNTIME_CACHE_DIR"] = str(cache)
    if dump:
        env["FLYDSL_DUMP_IR"] = "1"
        env["FLYDSL_DUMP_DIR"] = str(dump)
    r = subprocess.run([sys.executable, str(HERE / "probe.py"), str(cache), str(dump or ""), str(src),
                        ",".join(map(str, ms))], env=env, capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith("PROBE")]
    if not line:
        raise RuntimeError(r.stdout[-2000:] + r.stderr[-3000:])
    return json.loads(line[-1][5:])


def run():
    points, facts = [], {}
    tmp = Path(tempfile.mkdtemp(prefix="kb_mdb_"))
    try:
        # 1. dump with a primed cache
        cache = tmp / "cache"
        p1 = probe(cache, None, "delivered", [64])
        p2 = probe(cache, None, "delivered", [64])
        p3 = probe(cache, tmp / "dump64", "delivered", [64])
        skw = [k for k in p3["isa"] if k.startswith("skw_kernel")]
        facts["flydsl"] = p1["flydsl"]
        facts["pkl_after_prime"] = len(p1["pkl"])
        facts["pkl_after_dump_run"] = len(p3["pkl"])
        facts["isa_written_with_primed_cache"] = skw
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": 64, "probe": "dump with primed disk cache"}
        points.append(kb.value(place, [float(len(skw))], what="final ISA files written for the skw build (0 = cache hit)",
                               unit="files", line=73))
        points.append(kb.value(place, [float(len(set(p3["pkl"]) - set(p1["pkl"])))],
                               what="disk-cache entries the dump run added", unit="files", line=73))
        facts["first_call_s"] = {"cold": p1["cases"]["m=64"]["first_call_s"], "warm_cache": p2["cases"]["m=64"]["first_call_s"],
                                 "dump_on": p3["cases"]["m=64"]["first_call_s"]}

        # 2. three configs of one builder (m=4, 64, 128) dumped in one process
        p4 = probe(tmp / "cache_names", tmp / "dump_names", "delivered", [4, 64, 128])
        skw_dirs = sorted(k for k in p4["isa"] if k.startswith("skw_kernel"))
        base_dirs = sorted(k for k in p4["isa"] if not k.startswith("skw_kernel"))
        facts["delivered_dump_dirs_for_3_configs"] = skw_dirs
        facts["baseline_dump_dirs_for_3_cases"] = base_dirs
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": "4,64,128", "probe": "kernel names of 3 configs"}
        points.append(kb.value(place, [float(len({p4['isa'][k]['kernels'][0] for k in skw_dirs}))],
                               what="distinct kernel names of the delivered builder's 3 configs", unit="names", line=73))
        points.append(kb.value(place, [float(len({p4['isa'][k]['kernels'][0] for k in base_dirs}))],
                               what="distinct kernel names of the baseline (aiter FlyDSL hgemm) at the 3 cases",
                               unit="names", line=73))

        # 3. break on purpose in place, cache primed with the good build
        src = tmp / "edit"
        kb.unpack_impl(TEMPLATE, src)
        good = probe(tmp / "cache_edit", None, src, [64])
        shutil.copy(HERE / "broken_x2" / "kernel.py", src / "kernel.py")
        bad = probe(tmp / "cache_edit", None, src, [64])
        facts["break_snr_db"] = {"before_edit": good["cases"]["m=64"]["snr_db"], "after_edit": bad["cases"]["m=64"]["snr_db"]}
        place = {"op": "gemm", "n": 1024, "k": 7168, "m": 64, "probe": "in-place x2 edit, primed cache"}
        points.append(kb.value(place, [bad["cases"]["m=64"]["snr_db"]], what="SNR dB after the edit (x2 gives ~0)",
                               unit="dB", line=73))

        # 4. timing: binary compiled under FLYDSL_DUMP_IR=1 vs without, dump variable set during readings
        task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in (1, 4, 64, 128)]))
        fa, fb = tmp / "arm_dump", tmp / "arm_plain"
        kb.unpack_impl(TEMPLATE, fa); kb.unpack_impl(TEMPLATE, fb)
        plain = kb.load_dir(fb)
        dumped = kb.load_dir(fa)
        acc = {}
        for case in task.cases:
            os.environ.pop("FLYDSL_DUMP_IR", None)
            acc[(case, "plain")] = kb.accuracy(task, plain.run, case)["out"]["snr_db"]
            os.environ["FLYDSL_DUMP_IR"] = "1"; os.environ["FLYDSL_DUMP_DIR"] = str(tmp / "dump_timed")
            acc[(case, "dump")] = kb.accuracy(task, dumped.run, case)["out"]["snr_db"]
        facts["timed_dump_isa"] = sorted(os.listdir(tmp / "dump_timed")) if (tmp / "dump_timed").exists() else []
        facts["snr_db"] = {f"{c}/{a}": v for (c, a), v in acc.items()}
        for v in acc.values():
            assert v >= MIN_SNR, acc
        for case in task.cases:
            m = int(case.split("=")[1])
            arms = {"compiled with FLYDSL_DUMP_IR=1": dumped.run, "compiled without dump": plain.run}
            if m == 64:
                arms["compiled without dump (2nd label)"] = plain.run
            t = kb.time_kernels(task, case, arms)
            place = {"op": "gemm", "n": 1024, "k": 7168, "m": m,
                     "structure": "dot GEMV" if m <= 2 else "split-K-over-waves MFMA tile"}
            points.append(kb.point(place, t["compiled with FLYDSL_DUMP_IR=1"], t["compiled without dump"],
                                   labels=("compiled with FLYDSL_DUMP_IR=1", "compiled without dump"),
                                   claim="b", original=False, line=73))
            if m == 64:
                points.append(kb.point(place, t["compiled without dump"], t["compiled without dump (2nd label)"],
                                       labels=("compiled without dump", "compiled without dump (2nd label)"),
                                       control=True, line=73))
        os.environ.pop("FLYDSL_DUMP_IR", None); os.environ.pop("FLYDSL_DUMP_DIR", None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return {"points": points, "facts": facts,
            "finding": "FLYDSL_DUMP_IR=1 recompiles past a primed disk cache and adds nothing to it; the delivered "
                       "builder's configs share one kernel name (one dump folder, last build wins); an in-place "
                       "edit is seen by the cache; see the timing points for dump-on vs dump-off binaries."}

"""pitfalls/profiled_timer_floor.md, section Symptom, line 22 (E1, E2):
"Timed in a process that profiles the GPU queue, a kernel and its baseline that differ a lot read about the same,
both between 4.0 and 4.6 us. A 1.7 us bmm against a 2.6 us baseline read 4.09 against 4.10 us by CUDA events in a
process that forced queue profiling, and was judged not faster (E2). An empty kernel (a one-element zero_) read
4.19 us on a Kineto graph timer and 1.70 us replayed back to back in a graph without profiling (E1). A kernel
several times longer than the floor is not held to it."

Three rulers, the same arms on each:
  tracer  - kbcheck's own ruler (AKLR's rocprofiler-sdk kernel tracer over CUDA-graph replays, cache flushed
            before each call): the tracer of E4/E5.
  b2b     - b2b.py in a fresh process without AKLR: a graph of 100 back-to-back calls (no flush) replayed 5 times
            between CUDA events, no queue profiling.
  b2b_qp  - the same with GPU_FORCE_QUEUE_PROFILING=1 (E2's profiled ruler).
The b2b processes run while this process holds the card and keeps the pad quiet (kb.card + kb.quiet).
Arms: one-element zero_ (the empty kernel), zero_ of 16/64/128/256 MiB fp32 (kernels from ~2 to ~30 us), the
delivered FlyDSL bmm (bmm_n128_k512, cb9c0ab2) and aiter's CK batched gemm (the baseline) at batch 12, m = 8 and
m = 112. The Kineto graph timer of E1 is not rebuilt here.
"""
import json, os, subprocess, sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "pitfalls__profiled_timer_floor__00_symptom", "page": "pitfalls/profiled_timer_floor.md",
        "statements": [22]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/bmm_n128_k512/cb9c0ab24296486c.json"
ROUNDS = 16
ZEROS = [1, 1 << 22, 1 << 24, 1 << 25, 1 << 26]
LINE = 22


def b2b(names, m, force):
    env = dict(os.environ)
    env.pop("GPU_FORCE_QUEUE_PROFILING", None)
    if force:
        env["GPU_FORCE_QUEUE_PROFILING"] = "1"
    with kb.card(), kb.quiet(timeout=60):
        done = subprocess.run([sys.executable, str(HERE / "b2b.py"), str(HERE / "bmm_flydsl"), str(ROUNDS),
                               ",".join(names), str(m)], env=env, capture_output=True, text=True, timeout=600,
                              cwd=str(HERE))
    for line in done.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])["arms"]
    raise RuntimeError(done.stdout[-2000:] + done.stderr[-2000:])


def run():
    import torch
    points = []
    zero_names = [f"zero_{n}" for n in ZEROS]
    rulers = {"tracer": "AKLR rocprofiler-sdk tracer, flush per call",
              "b2b": "b2b graph replay, CUDA events, no queue profiling",
              "b2b_qp": "b2b graph replay, CUDA events, GPU_FORCE_QUEUE_PROFILING=1"}
    kernel = kb.load_dir(HERE / "bmm_flydsl")
    for m in (8, 112):
        case = f"batch=12,m={m}"
        task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"batch": 12, "m": m}]))
        acc = kb.accuracy(task, kernel.run, case)["out"]
        assert acc["snr_db"] > 30, acc
        names = ["bmm_flydsl", "bmm_ck"] + (zero_names if m == 8 else [])
        readings = {}
        # tracer: kbcheck's rounds on the same arms
        call, api = task.kernel_call(case), task.api_call(case)
        baseline = task.contract.baseline.baseline
        arms = {"bmm_flydsl": lambda: kernel.run(**call), "bmm_ck": lambda: baseline(**api)}
        if m == 8:
            arms["bmm_flydsl_again"] = lambda: kernel.run(**call)
            tensors = {n: torch.empty(int(n.split("_")[1]), dtype=torch.float32, device="cuda") for n in zero_names}
            for n in zero_names:
                arms[n] = (lambda t=tensors[n]: t.zero_())
        readings["tracer"] = kb.time_arms(task, arms, rounds=ROUNDS)
        readings["b2b"] = b2b(names, m, False)
        readings["b2b_qp"] = b2b(names, m, True)
        base = {"op": "bmm", "n": 128, "k": 512, "batch": 12, "m": m}
        if m == 8:
            points.append(kb.point({**base, "ruler": "tracer"}, readings["tracer"]["bmm_flydsl"],
                                   readings["tracer"]["bmm_flydsl_again"],
                                   labels=("flydsl bmm", "flydsl bmm, second label"), control=True, line=LINE))
        for ruler, label in rulers.items():
            r = readings[ruler]
            # the statement: under queue profiling the two read the same; without it the candidate is faster
            claim = {"tracer": "tie", "b2b": "a", "b2b_qp": "tie"}[ruler]
            points.append(kb.point({**base, "ruler": label}, r["bmm_flydsl"], r["bmm_ck"],
                                   labels=("flydsl bmm (delivered)", "aiter CK batched gemm (baseline)"),
                                   claim=claim, original=(m == 8 and ruler in ("b2b", "b2b_qp")), line=LINE))
            for arm in names:
                claimed = None
                if arm == "zero_1":
                    claimed = {"tracer": 4.4, "b2b": 1.70, "b2b_qp": 4.19}[ruler]
                points.append(kb.value({**base, "ruler": label, "arm": arm}, r[arm], what=f"{arm} time",
                                       claimed=claimed, original=(arm == "zero_1"), line=LINE))
        if m == 8:
            # the floor as a function of the kernel's own length: each profiled ruler against b2b, per arm
            for ruler in ("tracer", "b2b_qp"):
                for arm in names:
                    long_ = arm in zero_names[2:]
                    points.append(kb.point({"op": "zero_/bmm", "arm": arm, "ruler pair": f"b2b vs {ruler}"},
                                           readings["b2b"][arm], readings[ruler][arm],
                                           labels=(rulers["b2b"], rulers[ruler]),
                                           claim="tie" if long_ else "a", line=LINE,
                                           note="paired by round index across processes"))
    return {"points": points, "finding": "see verdict lines: per ruler the empty kernel's reading and the bmm pair"}

"""gemm/attribution.md §9, line 216 (E39):
"Do not trust an arm's first read at a single repetition. On an attention kernel such a read was +15% while three
normal runs read ±0.2%; that run also dumped its IR, so the two causes are not separated."

E39's kernel (a sparse-MLA decode producer of another project) is not on this machine. The relation is measured on
delivered FlyDSL GEMMs instead (mb/first_read.py, one fresh process and a fresh FlyDSL cache per arm): the first
reading after the build against the median of the next 16, on two rulers: one call between two CUDA events (the
single-repetition ruler, built in the child because kbcheck never reads one repetition) and kbcheck's graph ruler;
each with FLYDSL_DUMP_IR=1 and without, which separates the two causes E39 could not."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__attribution__09_9_readings_you_cannot_trust", "page": "gemm/attribution.md",
        "statements": [216]}

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl"
KERNELS = [(f"{IMPLS}/gemm_n1024_k7168/339a1e8f35d37e20.json", {"n": 1024, "k": 7168}, {"m": 64}),
           (f"{IMPLS}/gemm_n1536_k7168/17eecb89414d56ed.json", {"n": 1536, "k": 7168}, {"m": 4096})]


def child(impl, axes, case, dump: bool) -> dict:
    d = tempfile.mkdtemp(prefix="first_")
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=f"{d}/cache", FLYDSL_DUMP_DIR=f"{d}/dump")
    env.pop("FLYDSL_DUMP_IR", None)
    if dump:
        env["FLYDSL_DUMP_IR"] = "1"
    done = subprocess.run([sys.executable, str(HERE / "mb" / "first_read.py"), impl, json.dumps(axes),
                           json.dumps(case)], env=env, capture_output=True, text=True, timeout=400)
    line = next((x for x in done.stdout.splitlines() if x.startswith("RESULT ")), None)
    if line is None:
        raise RuntimeError(f"first_read.py failed: {done.stderr[-2000:]}")
    return json.loads(line[len("RESULT "):])


def run():
    kb.take_gpu()
    points, notes = [], []
    order = [False, True] if int(os.environ.get("KBCHECK_CHILD", "1")) % 2 else [True, False]
    for impl, axes, case in KERNELS:
        for dump in order:
            r = child(impl, axes, case, dump)
            name = f"{Path(impl).parent.name}/{Path(impl).stem}"
            place = {"op": "gemm", **axes, **case, "kernel": name, "dump_ir": dump}
            s1 = r["first_single"] / statistics.median(r["singles"])
            g1 = r["first_graph"] / statistics.median(r["graphs"])
            points.append(kb.value({**place, "ruler": "one call between CUDA events"}, [s1],
                                   what="first reading after the build over the median of the next 16", unit="x",
                                   claimed=1.1544 if dump else None, tolerance_pct=5.0, line=216, original=False,
                                   first_us=r["first_single"], median_us=statistics.median(r["singles"])))
            points.append(kb.value({**place, "ruler": "kbcheck graph reading"}, [g1],
                                   what="first reading after the build over the median of the next 16", unit="x",
                                   claimed=1.0, tolerance_pct=2.0, line=216, original=False,
                                   first_us=r["first_graph"], median_us=statistics.median(r["graphs"])))
            points.append(kb.value({**place, "ruler": "kbcheck graph reading"}, r["graphs"],
                                   what="kernel time, 16 rounds", unit="us", line=216))
            if dump == order[0]:
                points.append(kb.point({**place, "ruler": "kbcheck graph reading"}, r["graphs"], r["graphs_again"],
                                       labels=("same kernel", "same kernel again"), line=216, control=True))
            notes.append(f"{name} {case} dump_ir={int(dump)}: single first/median {s1:.2f} "
                         f"({r['first_single']:.1f}/{statistics.median(r['singles']):.1f} us), graph first/median {g1:.3f}")
    return {"points": points, "finding": "; ".join(notes)}

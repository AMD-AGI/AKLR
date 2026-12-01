"""Runs probe.py / probe_delivered.py in a child process without AKLR's kernel tracer (it drops CU masks), the card
held by this one; the ruler's control."""
import json, os, subprocess, sys
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = os.path.dirname(os.path.abspath(__file__))


def child(script, cfg, timeout=800):
    kb.take_gpu()
    proc = subprocess.run([sys.executable, os.path.join(HERE, script), json.dumps(cfg)], capture_output=True, text=True,
                          env={**os.environ, "KBCHECK_NO_TRACER": "1"}, timeout=timeout)
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if proc.returncode or not lines:
        raise RuntimeError(f"{script} failed ({proc.returncode}): {proc.stderr[-3000:]}")
    return json.loads(lines[-1][7:])


def ruler_control(line):
    """The ruler's floor: one delivered GEMM timed against itself under two labels."""
    tpl = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
    task = kb.Task(kb.schema_text(tpl, workloads=[{"m": 64}]))
    kernel = kb.load_impl(tpl)
    t = kb.time_kernels(task, task.cases[0], {"x": kernel.run, "y": kernel.run})
    return kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": 64}, t["x"], t["y"],
                    labels=("delivered ring GEMM", "delivered ring GEMM (again)"), control=True, line=line)

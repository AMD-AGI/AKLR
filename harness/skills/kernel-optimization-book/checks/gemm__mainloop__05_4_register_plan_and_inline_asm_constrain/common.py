"""Shared by the checks of this folder: run a test-kernel variant in its own process, turn its outcome into points."""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
GEMM_TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def run_variant(module, name, reps, timeout=120):
    """{'built': {...ISA facts}, 'wrong': [per repetition], 'outputs': n, 'outcome': 'ran'|'fault'|'hang'}."""
    try:
        done = subprocess.run([sys.executable, str(HERE / "runner.py"), module, name, str(reps)], cwd=HERE,
                              capture_output=True, text=True, timeout=timeout)
        stdout, code = done.stdout, done.returncode
        stderr = done.stderr
    except subprocess.TimeoutExpired as e:
        stdout, code, stderr = (e.stdout or b"").decode() if isinstance(e.stdout, bytes) else (e.stdout or ""), None, ""
    lines = [json.loads(l) for l in stdout.splitlines() if l.startswith("{")]
    built = next((l for l in lines if l["stage"] == "built"), None)
    ran = next((l for l in lines if l["stage"] == "ran"), None)
    if built is None:
        raise RuntimeError(f"{module}:{name} did not build: {stderr[-2000:]}")
    outcome = "ran" if ran else ("hang" if code is None else "fault")
    return {"built": built, "wrong": ran["wrong"] if ran else [], "outputs": ran["outputs"] if ran else None,
            "outcome": outcome, "stderr": stderr[-500:] if not ran else ""}


def wrong_point(line, place, result, *, claimed, what="fraction of outputs exact per launch", original=False):
    """A value point: the fraction of outputs exact per launch (a fault or hang reads 0, flagged in the place).
    ``claimed``: the fraction the statement implies for this arm (1.0: all exact), None where it says nothing."""
    total = result["outputs"] or 1
    measured = [1.0 - w / total for w in result["wrong"]] if result["outcome"] == "ran" else [0.0]
    place = {**place, "outcome": result["outcome"]}
    facts = {k: v for k, v in result["built"].items() if k not in ("stage", "isa")}
    return kb.value(place, measured, what=what, claimed=claimed, unit="", tolerance_pct=0.0,
                    original=original, line=line, facts=facts, isa=result["built"].get("isa"),
                    wrong=result["wrong"], outputs=result["outputs"])


def control_point(line):
    """The ruler's floor: the GEMM baseline (aiter) under two labels at one small place (n=1024, k=7168, m=16)."""
    task = kb.Task(kb.schema_text(GEMM_TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 16}]))
    case = task.cases[0]
    call, fn = task.api_call(case), task.contract.baseline.baseline
    times = kb.time_arms(task, {"aiter baseline": lambda: fn(**call), "aiter baseline again": lambda: fn(**call)})
    return kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": 16}, times["aiter baseline"],
                    times["aiter baseline again"], labels=("aiter baseline", "aiter baseline again"),
                    control=True, line=line)

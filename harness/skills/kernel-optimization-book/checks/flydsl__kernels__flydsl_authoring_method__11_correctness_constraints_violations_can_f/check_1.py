"""flydsl/kernels/flydsl_authoring_method.md line 195 (Correctness constraints, evidence E8):
"LDS limit per get_rocm_arch() (gfx950: 160 KiB) | exceeding it raises no Python exception (field, E8): the kernel
does not run, so a reused output buffer still passes a correctness check and timing still returns a number; only
stderr shows it, and the next PyTorch GPU kernel raises AcceleratorError"
E8: probe kernel over 163840 B of LDS, static or dynamic: no Python exception, 0 of 256 outputs written, the error only
on stderr; event timing still returned 21.9-24.1 us per call; the next PyTorch GPU kernel raised torch.AcceleratorError.

Not a speed statement. An int32 @flyc.jit probe kernel staging through LDS (lds/ldskern.py, 64 x 256 threads), run by
lds/probe.py in a fresh process per place with its own FlyDSL cache dir (so LLVM compiles again). Axes: LDS bytes
(at the limit 163840, just over 163856, 196608, 262144), static or dynamic SharedAllocator, timing ruler (the
evidence's torch.cuda.Event over eager calls, or AKLR's kb.time_arms). A 'reused' output buffer holds the correct
answer from a 65536 B build before the over-limit launch; its pass is judged on the host (y.cpu()), and separately by
torch.equal on the GPU. Each run gives one reading per flag; 3 runs give N=3."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__kernels__flydsl_authoring_method__11_correctness_constraints_violations_can_f",
        "page": "flydsl/kernels/flydsl_authoring_method.md", "statements": [195]}
HERE = Path(__file__).resolve().parent
LIMIT = 163840
# (lds bytes, static, ruler, original)
PLACES = [
    (196608, True, "events", True), (196608, False, "events", True),
    (163856, True, "events", False), (163856, False, "events", False),
    (LIMIT, True, "events", False), (LIMIT, False, "events", False),
    (262144, True, "aklr", False), (196608, False, "aklr", False), (LIMIT, True, "aklr", False),
]
RULER = {"events": "torch.cuda.Event over 20 eager calls", "aklr": "AKLR ruler (kb.time_arms graph readings)"}


def probe(nbytes, static, ruler):
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="kb195_"))
    p = subprocess.run([sys.executable, str(HERE / "lds" / "probe.py"), str(nbytes), "1" if static else "0", ruler],
                       capture_output=True, text=True, timeout=600, env=env)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE ")]
    if not line:
        raise RuntimeError(f"probe {nbytes} {static} {ruler} gave no result: {p.stderr[-2000:]}")
    out = json.loads(line[-1][6:])
    out["stderr_hip"] = int("hipErrorIllegalState" in p.stderr or "hipErrorInvalidValue" in p.stderr)
    out["stderr_llvm"] = int("exceeds limit" in p.stderr)
    return out


def run():
    points, rows = [], []
    for nbytes, static, ruler, original in PLACES:
        r = probe(nbytes, static, ruler)
        rows.append(r)
        over = nbytes > LIMIT
        place = {"op": "flydsl_lds_probe", "lds_bytes": nbytes, "lds_alloc": "static" if static else "dynamic",
                 "ruler": RULER[ruler]}
        f = dict(unit="flag", line=195, original=original)
        flag = lambda what, v, claimed=None: points.append(  # noqa: E731
            kb.value(place, [int(v)], what=what, claimed=claimed, **f))
        flag("launch returned without a Python exception (1=yes)", r["launch_raised"] is None and
             r["reused_raised"] is None, 1)
        if over:
            points.append(kb.value(place, [16384 - r.get("written", 16384)], what="outputs left unwritten of 16384",
                                   unit="count", claimed=16384, line=195, original=original))
            flag("HIP launch error on stderr (1=yes)", r["stderr_hip"], 1)
            flag("LLVM 'local memory exceeds limit' on stderr (1=yes)", r["stderr_llvm"])
        else:
            points.append(kb.value(place, [r.get("written", -1)], what="outputs written of 16384 (at the limit)",
                                   unit="count", claimed=16384, line=195, original=original))
            flag("no HIP launch error on stderr (1=clean)", not r["stderr_hip"], 1)
        flag("reused correct output buffer passes a host-side check after the launch (1=yes)", r.get("reused_pass"),
             1)
        flag("timing returned numbers without raising (1=yes)", r["time_raised"] is None and bool(r["times"]), 1)
        first = r["time_raised"] if ruler == "aklr" else r["torch_check"]
        flag("first torch GPU op after the launches raised AcceleratorError (1=yes; on the AKLR ruler: its own "
             "flush/sync)", "AcceleratorError" in (first or ""), 1 if over else None)
        flag("a further torch GPU op after that raised (1=yes; 0 = the error is consumed once raised)",
             r["next_torch"] is not None or r["after_torch"] is not None)
        if r.get("torch_check_value") is not None:
            flag("GPU torch.equal on the reused buffer, run after the error was consumed, returned True (1=yes)",
                 r["torch_check_value"])
        t = r["times"] or {}
        if ruler == "events" and t.get("probe"):
            points.append(kb.value(place, t["probe"], what="event time per call of the probe kernel",
                                   claimed=23.0 if over else None, line=195, original=original))
        if ruler == "aklr" and t.get("probe"):
            points.append(kb.point(place, t["probe"], t["probe_again"], labels=("probe at the LDS limit",
                                   "probe at the LDS limit again"), control=True, line=195))
            points.append(kb.point(place, t["good 65536 B"], t["probe"], labels=("probe, 65536 B LDS (runs)",
                                   "probe, 163840 B LDS (the limit)"), line=195))
    finding = "; ".join(
        f"{r['lds_bytes']}B {'s' if r['static'] else 'd'} {r['ruler']}: raised={r['launch_raised'] is not None} "
        f"written={r.get('written')} reused_pass={r.get('reused_pass')} stderr={r['stderr_hip']} "
        f"torch1={'AccelErr' if 'AcceleratorError' in (r['torch_check'] or '') else r['torch_check']} "
        f"torch2={r['next_torch']} t_med={ {k: round(statistics.median(v), 1) for k, v in (r['times'] or {}).items()} }"
        for r in rows)
    return {"points": points, "finding": finding, "rows": rows}

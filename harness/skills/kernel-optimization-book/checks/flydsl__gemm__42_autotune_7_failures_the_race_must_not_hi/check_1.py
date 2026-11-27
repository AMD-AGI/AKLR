"""flydsl/gemm.md line 493 (autotune §7 Failures the race must not hide, evidence E17):
"A configuration over the LDS limit raises nothing in FlyDSL. LLVM prints `local memory (N) exceeds limit` and the
compile returns; each launch then fails with `hipErrorIllegalState` (`hipErrorInvalidValue` for dynamic LDS) on
stderr only, and the output is not written (field, E17). The error stays pending until the next torch kernel raises
it as `AcceleratorError`. A race that checks outputs with a torch op (Turbo's `_dense_race`, FP8:3040-3058) drops
the configuration; one that only times it does not notice."

Not a kernel-speed statement: it is about what a race sees. Two candidates of an int32 @flyc.jit probe kernel that
stages through LDS (lds/ldskern.py, 64 blocks x 256 threads, output preset to -7): 'valid' with 65536 B of LDS and
'over' with more than the 163840 B limit, raced in a fresh process per place (lds/race.py, its own FlyDSL cache dir
so LLVM compiles again). Races:
  checked      each candidate launched eagerly, its output compared to the reference with torch.equal in try/except
               (as Turbo's _dense_race does); raise or mismatch drops it
  events       timing only: torch.cuda.Event around 20 eager calls (no torch kernel in between)
  graph_events timing only: torch.cuda.Event around 20 replays of the call captured in a CUDA graph
  aklr_ruler   timing only on AKLR's own ruler (kb.time_arms: eager warm-up calls, then graph readings with flushes)
The events races carry the control (the valid candidate under two labels). Each check run gives one reading per
flag; 3 runs give N=3."""
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "flydsl__gemm__42_autotune_7_failures_the_race_must_not_hi", "page": "flydsl/gemm.md",
        "statements": [493]}
HERE = Path(__file__).resolve().parent
LIMIT = 163840
# (race, over bytes, static, order, original)
PLACES = [
    ("checked", 196608, True, "valid_first", True), ("checked", 196608, False, "valid_first", True),
    ("checked", 262144, True, "over_first", False), ("checked", 163856, False, "over_first", False),
    ("events", 196608, True, "valid_first", True), ("events", 196608, False, "over_first", False),
    ("graph_events", 196608, True, "valid_first", False), ("graph_events", 196608, False, "valid_first", False),
    ("timing", 196608, True, "valid_first", False), ("timing", 196608, False, "valid_first", False),
]
RACE = {"checked": "output checked by torch.equal after an eager launch",
        "events": "timing only, torch.cuda.Event over 20 eager calls",
        "graph_events": "timing only, torch.cuda.Event over 20 CUDA-graph replays",
        "timing": "timing only, AKLR ruler (kb.time_arms, eager warm-up + graph readings)"}


def race(kind, nbytes, static, order):
    env = dict(os.environ, FLYDSL_RUNTIME_CACHE_DIR=tempfile.mkdtemp(prefix="kb42_"))
    p = subprocess.run([sys.executable, str(HERE / "lds" / "race.py"), str(nbytes), "1" if static else "0", kind, order],
                       capture_output=True, text=True, timeout=600, env=env)
    line = [ln for ln in p.stdout.splitlines() if ln.startswith("RACE ")]
    if not line:
        raise RuntimeError(f"race {kind} {nbytes} {static} gave no result: {p.stderr[-2000:]}")
    out = json.loads(line[-1][5:])
    out["llvm_line"] = int("exceeds limit" in p.stderr)
    out["hip_illegal_state"] = int("hipErrorIllegalState" in p.stderr)
    out["hip_invalid_value"] = int("hipErrorInvalidValue" in p.stderr)
    return out


def run():
    points, rows = [], []
    for kind, nbytes, static, order, original in PLACES:
        r = race(kind, nbytes, static, order)
        rows.append(r)
        place = {"op": "flydsl_race", "race": RACE[kind], "lds_bytes_over": nbytes,
                 "lds_alloc": "static" if static else "dynamic", "order": order.replace("_", " ")}
        f = dict(unit="flag", line=493, original=original)
        points.append(kb.value(place, [r["llvm_line"]], what="LLVM 'local memory exceeds limit' on stderr (1=yes)",
                               claimed=1, **f))
        points.append(kb.value(place, [r["hip_illegal_state"] if static else r["hip_invalid_value"]],
                               what="hipErrorIllegalState (static) / hipErrorInvalidValue (dynamic) on stderr (1=yes)",
                               claimed=1, **f))
        points.append(kb.value(place, [r["written"]["over"]], what="outputs the over-limit candidate wrote of 16384",
                               unit="count", line=493, original=original))
        if kind == "checked":
            points.append(kb.value(place, [int("over" in r["dropped"])], what="race dropped the over-limit candidate",
                                   claimed=1, **f))
            points.append(kb.value(place, [int("valid" in r["kept"])], what="race kept the valid candidate",
                                   claimed=1, **f))
            points.append(kb.value(place, [int("AcceleratorError" in r["dropped"].get("over", ""))],
                                   what="drop came from AcceleratorError raised by the torch op (0=output mismatch)",
                                   **f))
            continue
        points.append(kb.value(place, [int(r["race_error"] is not None)],
                               what="the timing race raised (1=noticed)", claimed=None, **f))
        points.append(kb.value(place, [int(r["next_torch"] is not None)],
                               what="first torch kernel after the race raised AcceleratorError (1=yes)", **f))
        if r["times"]:
            t = r["times"]
            points.append(kb.point(place, t["valid"], t["over"], labels=("valid 65536 B LDS", "over-limit LDS"),
                                   claim="tie", line=493, original=original))
            points.append(kb.point(place, t["valid"], t["valid_again"],
                                   labels=("valid 65536 B LDS", "valid 65536 B LDS again"), control=True,
                                   line=493, original=original))
            points.append(kb.value(place, [int(r["winner"] == "over")],
                                   what="the timing race picked the over-limit candidate (1=yes)", **f))
    chk = [r for r in rows if r["kind"] == "checked"]
    tim = [r for r in rows if r["kind"] != "checked"]
    med = {f"{r['kind']}/{'s' if r['static'] else 'd'}": {k: round(statistics.median(v), 2) for k, v in r["times"].items()}
           for r in tim if r.get("times")}
    finding = (f"checked races dropped the over-limit candidate {sum('over' in r['dropped'] for r in chk)}/{len(chk)} "
               f"and kept the valid {sum('valid' in r['kept'] for r in chk)}/{len(chk)}; timing-only races that "
               f"raised: {[(r['kind'], r['static']) for r in tim if r['race_error']]}; over-limit wrote "
               f"{[r['written']['over'] for r in rows]} outputs; median us {med}")
    return {"points": points, "finding": finding, "rows": rows}

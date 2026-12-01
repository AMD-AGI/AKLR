"""Two candidate configurations of the LDS probe kernel (lds/ldskern.py) raced in one fresh process:
python3 race.py <over_bytes> <static 1|0> <timing|checked> [order: valid_first|over_first].
'valid' stages through 65536 B of LDS, 'over' through <over_bytes> (over the 163840 B limit). Each is its own module
of ldskern, imported with its own LDS_BYTES.
- timing: a race that only times, on AKLR's ruler (kb.time_arms: 3 eager warm-up calls, then graph replays with the
  cache flushed), arms valid, valid again (the control) and over; then the outputs' state.
- checked: a race in the manner of Turbo's _dense_race: each candidate launched eagerly into an output preset to -7,
  then compared with the reference by a torch op (torch.equal) inside try/except; a candidate that raises or
  mismatches is dropped.
Prints one JSON line 'RACE {...}'."""
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/exp")
over_bytes, static, kind = int(sys.argv[1]), sys.argv[2], sys.argv[3]
order = sys.argv[4] if len(sys.argv) > 4 else "valid_first"
VALID = 65536
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

import kbcheck as kb  # noqa: E402  (first: AKLR's tracer must register before the first kernel)
import torch  # noqa: E402
import flydsl.expr as fx  # noqa: E402


def module(name, nbytes):
    os.environ["LDS_BYTES"], os.environ["LDS_STATIC"] = str(nbytes), static
    spec = importlib.util.spec_from_file_location(name, HERE / "ldskern.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def exc(e):
    return f"{type(e).__module__}.{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"


mods = {"valid": module("ldskern_valid", VALID), "over": module("ldskern_over", over_bytes)}
N = mods["valid"].N
x = torch.arange(N, dtype=torch.int32, device="cuda")
ref = x.view(-1, 256).flip(1).reshape(-1) + 1
ys = {k: torch.full_like(x, -7) for k in mods}
torch.cuda.synchronize()
out = {"over_bytes": over_bytes, "static": static == "1", "kind": kind, "order": order}


def launch(k):
    mods[k].launch(x, ys[k], fx.Stream(torch.cuda.current_stream()))


if kind == "timing":
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))
    arms = {"valid": lambda: launch("valid"), "valid_again": lambda: launch("valid"), "over": lambda: launch("over")}
    try:
        out["times"] = kb.time_arms(task, arms, rounds=16)
        out["race_error"] = None
    except BaseException as e:  # noqa: BLE001
        out["times"], out["race_error"] = None, exc(e)
    try:
        torch.cuda.synchronize()
        out["sync"] = None
    except BaseException as e:  # noqa: BLE001
        out["sync"] = exc(e)
    out["written"] = {k: int((ys[k].cpu() != -7).sum()) for k in ys}
    try:
        z = torch.ones(1024, device="cuda") * 3.0
        torch.cuda.synchronize()
        out["next_torch"] = None
    except BaseException as e:  # noqa: BLE001
        out["next_torch"] = exc(e)
    if out["times"]:
        best = min(out["times"], key=lambda k: sorted(out["times"][k])[8])
        out["winner"] = best
elif kind in ("events", "graph_events"):
    # a race that only times, on its own ruler: torch.cuda.Event around 20 back-to-back calls after 3 warm-up
    # calls (eager launches), or around 20 replays of the call captured in a CUDA graph; no torch kernel in between
    # (the card held and the pad quiet through kbcheck)
    names = ["valid", "valid_again", "over"] if order == "valid_first" else ["over", "valid", "valid_again"]
    calls = {}
    for k in names:
        m = "valid" if k == "valid_again" else k  # the control: the valid candidate under a second label
        if kind == "graph_events":
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                launch(m)
            calls[k] = g.replay
        else:
            calls[k] = (lambda m=m: launch(m))
    out["times"], out["race_error"] = {k: [] for k in names}, None
    try:
        with kb.card(), kb.quiet():
            for _ in range(16):
                for k in names:
                    for _ in range(3):
                        calls[k]()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record()
                    for _ in range(20):
                        calls[k]()
                    e1.record()
                    e1.synchronize()
                    out["times"][k].append(e0.elapsed_time(e1) * 1000.0 / 20)
    except BaseException as e:  # noqa: BLE001
        out["race_error"] = exc(e)
    out["written"] = {k: int((ys[k].cpu() != -7).sum()) for k in ys}
    try:
        z = torch.ones(1024, device="cuda") * 3.0
        torch.cuda.synchronize()
        out["next_torch"] = None
    except BaseException as e:  # noqa: BLE001
        out["next_torch"] = exc(e)
    if out["race_error"] is None:
        out["winner"] = min(["valid", "over"], key=lambda k: sorted(out["times"][k])[8])
else:
    names = ["valid", "over"] if order == "valid_first" else ["over", "valid"]
    out["kept"], out["dropped"] = [], {}
    for k in names:
        try:
            ys[k].fill_(-7)
            launch(k)
            if torch.equal(ys[k], ref):  # the torch op that checks the output
                out["kept"].append(k)
            else:
                out["dropped"][k] = "mismatch"
        except BaseException as e:  # noqa: BLE001
            out["dropped"][k] = exc(e)
    out["written"] = {k: int((ys[k].cpu() != -7).sum()) for k in ys}
print("RACE " + json.dumps(out), flush=True)

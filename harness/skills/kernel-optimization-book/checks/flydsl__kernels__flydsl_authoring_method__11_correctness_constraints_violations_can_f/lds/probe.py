"""One fresh process per place: python3 probe.py <lds_bytes> <static 1|0> <ruler events|aklr>.
Launches the LDS probe kernel (ldskern.py, 64 blocks x 256 threads, y[b*256+t] = x[b*256+255-t] + 1) with
<lds_bytes> of LDS and records, in this order:
  launch_raised   a Python exception from the first eager launch (into y_fresh, preset to -7)
  reused_raised / a second launch into y_reused, a buffer holding the correct answer from a 65536 B build of the
  reused_pass     same kernel (a reused output buffer); then compared with the reference ON THE HOST (y.cpu())
  cpu_raised      whether the device-to-host copy raised
  written         elements of y_fresh the kernel wrote (of 16384)
  times / time_raised  timing of the kernel alone: 'events' = torch.cuda.Event around 20 eager calls x 16 rounds
                  (the evidence's ruler, card held and pad quiet via kbcheck); 'aklr' = kb.time_arms (graph readings)
  torch_check     torch.equal(y_reused, ref) on the GPU: None or the exception
  next_torch      the next torch kernel (ones*3, synchronize): None or the exception
  after_torch     one more torch kernel after that: None or the exception (is the error cleared once raised?)
Prints one JSON line 'PROBE {...}'."""
import importlib.util
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/exp")
nbytes, static, ruler = int(sys.argv[1]), sys.argv[2], sys.argv[3]
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"

import kbcheck as kb  # noqa: E402  (first: AKLR's tracer registers before the first kernel)
import torch  # noqa: E402
import flydsl.expr as fx  # noqa: E402


def module(name, n):
    os.environ["LDS_BYTES"], os.environ["LDS_STATIC"] = str(n), static
    spec = importlib.util.spec_from_file_location(name, HERE / "ldskern.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def exc(e):
    return f"{type(e).__module__}.{type(e).__name__}: {str(e).splitlines()[0][:160] if str(e) else ''}"


def attempt(fn):
    try:
        fn()
        return None
    except BaseException as e:  # noqa: BLE001
        return exc(e)


good, probe = module("ldskern_good", 65536), module("ldskern_probe", nbytes)
N = good.N
x = torch.arange(N, dtype=torch.int32, device="cuda")
ref = x.view(-1, 256).flip(1).reshape(-1) + 1
ref_host = ref.cpu()
y_fresh = torch.full_like(x, -7)
y_reused = torch.full_like(x, -7)
y_scratch = torch.full_like(x, -7)
stream = lambda: fx.Stream(torch.cuda.current_stream())  # noqa: E731
good.launch(x, y_reused, stream())          # the reused buffer now holds a correct answer
torch.cuda.synchronize()
good_ok = bool(torch.equal(y_reused, ref))
out = {"lds_bytes": nbytes, "static": static == "1", "ruler": ruler, "good_build_correct": good_ok}

out["launch_raised"] = attempt(lambda: probe.launch(x, y_fresh, stream()))
out["reused_raised"] = attempt(lambda: probe.launch(x, y_reused, stream()))
host = {}
out["cpu_raised"] = attempt(lambda: host.update(fresh=y_fresh.cpu(), reused=y_reused.cpu()))
if host:
    out["written"] = int((host["fresh"] != -7).sum())
    out["fresh_correct"] = bool(torch.equal(host["fresh"], ref_host))
    out["reused_pass"] = bool(torch.equal(host["reused"], ref_host))

launch = lambda: probe.launch(x, y_scratch, stream())  # noqa: E731
if ruler == "aklr":
    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": 1}]))
    goodl = lambda: good.launch(x, y_scratch, stream())  # noqa: E731
    res = {}
    out["time_raised"] = attempt(lambda: res.update(kb.time_arms(task, {"probe": launch, "probe_again": launch,
                                                                        "good 65536 B": goodl}, rounds=16)))
    out["times"] = res or None
else:
    times = []

    def events():
        with kb.card(), kb.quiet():
            for _ in range(16):
                for _ in range(3):
                    launch()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(20):
                    launch()
                e1.record()
                e1.synchronize()
                times.append(e0.elapsed_time(e1) * 1000.0 / 20)
    out["time_raised"] = attempt(events)
    out["times"] = {"probe": times} if times else None

eq = {}
out["torch_check"] = attempt(lambda: eq.update(v=bool(torch.equal(y_reused, ref))))
out["torch_check_value"] = eq.get("v")


def kern():
    z = torch.ones(1024, device="cuda") * 3.0
    torch.cuda.synchronize()


out["next_torch"] = attempt(kern)
out["after_torch"] = attempt(kern)
print("PROBE " + json.dumps(out), flush=True)

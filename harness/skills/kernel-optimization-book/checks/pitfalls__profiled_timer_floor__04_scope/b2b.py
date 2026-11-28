"""Rulers run as child processes of the check (they must not share the check's process: it registers AKLR's
rocprofiler-sdk tracer at import). Each builds one CUDA graph of CALLS back-to-back calls of the kernel (no cache
flush) per loop count. MODE=events: replay timed with CUDA events, time / CALLS. MODE=kineto: one replay under
torch.profiler, the median of the spin/fill kernels' durations. The parent sets or clears
GPU_FORCE_QUEUE_PROFILING. Protocol: prints 'ready', then for each 'go' on stdin takes one reading of every loop
count in argv and prints them as JSON; the parent holds kbcheck's card and quiet block meanwhile."""
import json, os, statistics, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from spin import Spin

CALLS = 200
MODE = os.environ.get("MODE", "events")
counts = [int(x) for x in sys.argv[1:]]
s = Spin(int(os.environ.get("SPIN_GRID", "256")))
graphs = {}
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    for n in counts:
        f = s.arm(n)
        for _ in range(3):
            f()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for _ in range(CALLS if MODE == "events" else 40):
                f()
        g.replay(); torch.cuda.synchronize()
        graphs[n] = g


def kineto(n):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        graphs[n].replay(); torch.cuda.synchronize()
    durs = [e.device_time for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA and ("spin" in e.name or "fill" in e.name or "zero" in e.name.lower() or "elementwise" in e.name.lower())]
    return statistics.median(durs) if durs else float("nan")


if MODE == "kineto":
    for n in counts:
        kineto(n)  # profiler warm-up
print("ready", flush=True)
for line in sys.stdin:
    if line.strip() != "go":
        break
    out = {}
    for n in counts:
        if MODE == "kineto":
            out[n] = kineto(n)
            continue
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        graphs[n].replay()
        a.record(); graphs[n].replay(); b.record(); torch.cuda.synchronize()
        out[n] = a.elapsed_time(b) * 1000.0 / CALLS
    print(json.dumps(out), flush=True)

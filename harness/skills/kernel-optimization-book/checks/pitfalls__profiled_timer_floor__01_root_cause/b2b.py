"""Back-to-back ruler: each arm captured R times in one CUDA graph (no cache flush), the graph replayed between two
CUDA events, the time divided by R. Run as a child with KBCHECK_NO_TRACER=1, so AKLR's rocprofiler-sdk tracer is
not registered; the parent holds the card. Prints one JSON line: {label: [us per reading]} and the process facts."""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import arms as A  # noqa: E402

R, READINGS = 100, 8
task = A.bmm_task()
arms = A.make_arms(task)
stream = torch.cuda.Stream()
graphs = {}
with torch.cuda.stream(stream):
    for label, fn in arms.items():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            for _ in range(R):
                fn()
        graphs[label] = g
    for g in graphs.values():
        g.replay()
    torch.cuda.synchronize()
    out = {label: [] for label in arms}
    for index in range(READINGS):
        for label in random.Random(index).sample(list(arms), k=len(arms)):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[label].replay()
            end.record()
            torch.cuda.synchronize()
            out[label].append(start.elapsed_time(end) * 1000.0 / R)
with open("/proc/self/maps") as maps:
    sdk = any("librocprofiler-sdk.so" in line for line in maps)
print("B2B " + json.dumps({"times": out, "rocprofiler_sdk_mapped": sdk,
                           "aklr_tracer_imported": "aklr.core.utils.testing" in sys.modules,
                           "force_queue_profiling": os.environ.get("GPU_FORCE_QUEUE_PROFILING", "")}))

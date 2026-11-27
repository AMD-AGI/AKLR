"""A delivered kernel called in a loop for a while (no timing), for rocprofv3 to attach to: torch cannot be
imported under rocprofv3 1.3.5 (it hangs in rocm_sdk's preload of rocprofiler-sdk), so the profiler attaches to
this process instead. python3 flydsl_loop.py <impl json> <axes json> <case axes json> <seconds>"""
import json
import sys
import time

sys.path.insert(0, "/exp")
import kbcheck as kb

impl, axes, case, seconds = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3]), float(sys.argv[4])
task = kb.Task(kb.schema_text(impl, axes=axes, workloads=[case]))
kernel = kb.load_impl(impl)
call = task.kernel_call(task.cases[0])
import torch

kernel.run(**call)
torch.cuda.synchronize()
print("READY", flush=True)
end = time.time() + seconds
while time.time() < end:
    kernel.run(**call)
    torch.cuda.synchronize()
    time.sleep(0.01)
print("DONE", flush=True)

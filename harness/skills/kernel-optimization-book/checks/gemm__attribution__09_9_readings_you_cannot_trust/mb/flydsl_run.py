"""Run one delivered kernel a few times at one case (no timing): the program check_1 profiles with rocprofv3's
kernel trace, built with FLYDSL_DEBUG_DUMP_ASM so the ISA it ran is on disk beside the trace.
python3 flydsl_run.py <impl json> <axes json> <case axes json>"""
import json
import sys

import rocm_sdk

# under rocprofv3 1.3.5, torch's import hangs in rocm_sdk's preload: amd_comgr aborts on LLVM options registered twice, and
# the profiler's own libraries are loaded already: skip those
_preload = rocm_sdk.preload_libraries
rocm_sdk.preload_libraries = lambda *names, **kw: _preload(
    *[n for n in names if not n.startswith(("rocprofiler", "roctracer", "roctx", "amd_comgr"))], **kw)

sys.path.insert(0, "/exp")
import kbcheck as kb

impl, axes, case = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
task = kb.Task(kb.schema_text(impl, axes=axes, workloads=[case]))
kernel = kb.load_impl(impl)
call = task.kernel_call(task.cases[0])
import torch

for _ in range(3):
    kernel.run(**call)
torch.cuda.synchronize()
print("OK", task.cases[0])

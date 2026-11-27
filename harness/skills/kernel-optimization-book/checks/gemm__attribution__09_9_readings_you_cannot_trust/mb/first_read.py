"""One arm's first reading after its build against its later readings, in a fresh process with a fresh FlyDSL cache
(the parent sets FLYDSL_RUNTIME_CACHE_DIR, and FLYDSL_DUMP_IR for the dump arm). Two rulers:
  single:  one call between two torch.cuda.Event records, no cache flush, inside kb.quiet (the REPS=1 ruler of E39,
           built here because kbcheck's own ruler never reads a single repetition);
  graph:   kbcheck's ruler (AKLR's graph reading: the call replayed in a CUDA graph for 20 ms, flush taken out);
           16 rounds after it, the same kernel under two labels (the control).
The build (first call, the compile) is outside both. Prints one JSON line.
python3 first_read.py <impl json> <axes json> <case axes json>"""
import json
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

impl, axes, case = sys.argv[1], json.loads(sys.argv[2]), json.loads(sys.argv[3])
task = kb.Task(kb.schema_text(impl, axes=axes, workloads=[case]))
kernel = kb.load_impl(impl)
call = task.kernel_call(task.cases[0])
import torch

kb.take_gpu()
clock = task.clock()
kernel.run(**call)  # the build
torch.cuda.synchronize()


def single() -> float:
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    with kb.quiet():
        start.record()
        kernel.run(**call)
        end.record()
        end.synchronize()
    return start.elapsed_time(end) * 1000.0


first_single = single()
with kb.quiet():
    first_graph = clock.graph_reading(lambda: kernel.run(**call)) * 1000.0
singles = [single() for _ in range(16)]
timed = kb.time_arms(task, {"k": lambda: kernel.run(**call), "k_again": lambda: kernel.run(**call)}, rounds=16)
graphs = timed["k"]
print("RESULT " + json.dumps({"case": task.cases[0], "first_single": first_single, "first_graph": first_graph,
                              "singles": singles, "graphs": graphs,
                              "graphs_again": timed["k_again"]}), flush=True)

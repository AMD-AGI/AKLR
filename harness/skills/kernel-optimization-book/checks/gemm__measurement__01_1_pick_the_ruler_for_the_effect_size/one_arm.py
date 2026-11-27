"""One process per arm: time one delivered kernel at each case alone (the one-process-per-arm ruler, on kbcheck's
graph timer), print {case: median_us} as JSON on the last line. Args: <json spec>."""
import json, statistics, sys
sys.path.insert(0, "/exp")
import kbcheck as kb

spec = json.loads(sys.argv[1])        # {"template":..., "axes":{...}, "cases": {"m=8": impl_path or "baseline", ...}}
workloads = [{"m": int(c.split("=")[1])} for c in spec["cases"]]
task = kb.Task(kb.schema_text(spec["template"], axes=spec["axes"], workloads=workloads))
loaded = {}
out = {}
for case in task.cases:
    path = spec["cases"][case]
    if path == "baseline":
        out[case] = statistics.median(kb.time_baseline(task, case, readings=spec.get("readings", 16)))
        continue
    if path not in loaded:
        loaded[path] = kb.load_impl(path)
    out[case] = statistics.median(kb.time_kernel(task, loaded[path].run, case, readings=spec.get("readings", 16)))
print(json.dumps(out))

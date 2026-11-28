"""One process of one arm for check_3: AKLR's graph timer on a delivered kernel, prints the readings as JSON."""
import json
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

template, axis, size = sys.argv[1], sys.argv[2], int(sys.argv[3])
task = kb.Task(kb.schema_text(template, workloads=[{axis: size}]))
kernel = kb.load_impl(template)
print("READINGS " + json.dumps(kb.time_kernel(task, kernel.run, task.cases[0], readings=8)))

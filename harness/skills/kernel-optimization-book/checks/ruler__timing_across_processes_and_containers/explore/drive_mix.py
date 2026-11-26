"""Which tensor's allocation moves the time: kernel X on copy 1 with one tensor swapped for copy 2's."""
import json, os, sys, statistics
sys.path.insert(0, "/shared/checks/ruler__timing_across_processes_and_containers")
import _probe as P
import kbcheck as kb
out = sys.argv[1]
batches = [int(x) for x in os.environ.get("BATCHES", "8,512").split(",")]
task = P.mqa_task(batches); run = kb.load_impl(P.MQA).run
base = task.contract.baseline.baseline
rec = {"cases": {}}
for case in task.cases:
    (a1, c1), (a2, c2) = P.copies(task, case)
    arms = {}
    for name, fn, A, C in (("X", run, None, None), ("Y", base, None, None)):
        src1 = c1 if name == "X" else a1
        src2 = c2 if name == "X" else a2
        arms[f"{name} all copy1"] = (fn, dict(src1))
        arms[f"{name} all copy2"] = (fn, dict(src2))
        for key in ("kv_cache", "block_tables", "logits"):
            mixed = dict(src1); mixed[key] = src2[key]
            arms[f"{name} copy1 but {key} of copy2"] = (fn, mixed)
    times = kb.time_arms(task, {k: (lambda f=f, a=a: f(**a)) for k, (f, a) in arms.items()})
    med = {k: statistics.median(v) for k, v in times.items()}
    rec["cases"][case] = {"med": med, "times": times}
    print(case[:10], {k: round(v, 1) for k, v in med.items()}, flush=True)
with open(out, "a") as f:
    f.write(json.dumps(rec) + "\n")

"""Experiment driver: one condition, one fresh process. Writes a JSON line of ratios to the file in argv[1]."""
import json, os, sys, time, statistics, math
sys.path.insert(0, "/shared/checks/ruler__timing_across_processes_and_containers")
import _probe as P  # imports kbcheck first
import kbcheck as kb
import torch

out = sys.argv[1]
filler_gib = float(os.environ.get("FILLER_GIB", "0"))
mode = os.environ.get("FILLER_MODE", "freed")       # freed (del, cache kept), held, emptied (del + empty_cache)
batches = [int(x) for x in os.environ.get("BATCHES", "4,32,256,512").split(",")]
order = os.environ.get("ORDER", "fwd")
op = os.environ.get("OP", "mqa")
seed = int(os.environ.get("SEED", "0"))

filler = None
if filler_gib:
    filler = torch.empty(int(filler_gib * 2**30), dtype=torch.uint8, device="cuda")
    filler.fill_(1)
    if mode in ("freed", "emptied"):
        del filler; filler = None
        if mode == "emptied":
            torch.cuda.synchronize(); torch.cuda.empty_cache()

rec = {"cond": {"filler_gib": filler_gib, "mode": mode, "order": order, "op": op, "seed": seed}, "pid": os.getpid(),
       "cases": {}}
if op == "mqa":
    task = P.mqa_task(batches); run = kb.load_impl(P.MQA).run; xl = "flydsl whole-page"
else:
    task = P.gemm_task(batches); run = kb.load_impl(P.GEMM).run; xl = "flydsl gemm"
cases = task.cases if order == "fwd" else list(reversed(task.cases))
for case in cases:
    t0 = time.time()
    times, desc = P.read_case(task, case, run, xl, seed=seed)
    g = lambda k: times[k]
    def r(a, b):
        return kb.ratio_bounds(g(a), g(b))[0]
    X1, Y1, X2, Y2 = (f"{xl} @copy1", "aiter baseline @copy1", f"{xl} @copy2", "aiter baseline @copy2")
    rec["cases"][case] = {
        "ruler": r(X1, Y2), "shared1": r(X1, Y1), "shared2": r(X2, Y2), "allocX": r(X1, X2), "allocY": r(Y1, Y2),
        "med": {k: statistics.median(v) for k, v in times.items()}, "desc": desc, "secs": time.time() - t0,
        "times": times}
    c = rec["cases"][case]
    print(case, {k: round(c[k], 4) for k in ("ruler", "shared1", "shared2", "allocX", "allocY")}, round(c["secs"]), flush=True)
try:
    import aiter.plugin as ap
    d = ap.last_decision(); rec["aiter_route"] = repr(d)[:300]
except Exception as e:
    rec["aiter_route"] = repr(e)[:200]
print("route", rec["aiter_route"])
with open(out, "a") as f:
    f.write(json.dumps(rec) + "\n")

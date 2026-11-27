"""One process of the cache-key probe. argv[1]: JSON list of steps. Prints one JSON line: the values read.
Steps: {"op": "make", "source": s, "v": int} (new factory call, new jit object), {"op": "set", "v": int}
(mutate the closure dict / rebind the closure scalar of the current jit object), {"op": "env", "v": int}
(os.environ["KBPROBE_V"]), {"op": "call", "rows": n} (launch, read y[0] - x[0] and the mismatch count)."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import torch
if len(sys.argv) > 2 and sys.argv[2] == "aklr":
    # AKLR's launch path: its launch cache (installed by FlyDSLBuilder / kb.load_dir) for modules named _aklr_flydsl_*
    import importlib.util
    from aklr.core.jit import flydsl_cache
    flydsl_cache.install()
    spec = importlib.util.spec_from_file_location("_aklr_flydsl_kbprobe", HERE / "kern.py")
    kern = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kern
    spec.loader.exec_module(kern)
else:
    sys.path.insert(0, str(HERE))
    import kern

out = []
launch = setter = cfg = None
for step in json.loads(sys.argv[1]):
    op = step["op"]
    if op == "make":
        cfg = {"v": step["v"]}
        launch, setter = kern.make(step["source"], cfg)
    elif op == "set":
        cfg["v"] = step["v"]
        setter(step["v"])
    elif op == "env":
        os.environ["KBPROBE_V"] = str(step["v"])
    elif op == "call":
        rows = step.get("rows", kern.N)
        x = torch.arange(rows, dtype=torch.int32, device="cuda")
        y = torch.zeros_like(x)
        launch(x, y, torch.cuda.current_stream())
        torch.cuda.synchronize()
        d = (y[:kern.N] - x[:kern.N]).cpu()
        out.append({"value": int(d[0]), "uniform": bool((d == d[0]).all())})
print("KBPROBE " + json.dumps(out))

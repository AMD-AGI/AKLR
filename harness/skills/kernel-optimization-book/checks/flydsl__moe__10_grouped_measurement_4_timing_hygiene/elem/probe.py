"""One process of the cache-key experiment: python3 probe.py <scenario> <arg> <own|aklr>; prints one JSON line.
Every call runs y = f(x) on x = 0..2047 (int32) and reports how many elements got x + 1 (version 1's result) and how
many x + 2 (version 2's). The disk cache is wherever FLYDSL_RUNTIME_CACHE_DIR points (the parent sets it)."""
import importlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, "/exp")
scenario, arg, path = sys.argv[1], sys.argv[2], sys.argv[3]

import torch  # noqa: E402

if path == "aklr":
    import kbcheck as kb  # noqa: E402  (AKLR's launch cache, as AKLR serves a FlyDSL kernel)
import flydsl.expr as fx  # noqa: E402


def use_helper(version):
    for old in [p for p in sys.path if p.startswith(str(HERE)) and not p.endswith("kern")]:
        sys.path.remove(old)
    sys.path.insert(0, str(HERE / version))


def load(entry):
    if path == "aklr":
        return kb.load_dir(HERE / "kern", entry=f"{entry}.py")
    if str(HERE / "kern") not in sys.path:
        sys.path.insert(0, str(HERE / "kern"))
    return importlib.import_module(entry)


def call(launch):
    x = torch.arange(2048, dtype=torch.int32, device="cuda")
    y = torch.full_like(x, -7)
    launch(x, y, fx.Stream(torch.cuda.current_stream()))
    torch.cuda.synchronize()
    d = y - x
    return {"v1": int((d == 1).sum()), "v2": int((d == 2).sum())}


calls = []
if scenario == "helper":  # arg: the helper folder (v1, v2, v2alias); kernel module elem (or elem_b with a 'b:' prefix)
    entry = "elem_b" if arg.startswith("b:") else "elem"
    use_helper(arg.split(":")[-1])
    calls.append(call(load(entry).launch))
elif scenario == "reload":  # version 1, then the helper and the kernel module loaded again under the same names
    use_helper("v1")
    mod = load("elem")
    calls.append(call(mod.launch))
    use_helper("v2")
    importlib.reload(sys.modules["kb10_helper"])
    mod = importlib.reload(mod) if path == "own" else load("elem")
    calls.append(call(mod.launch))
elif scenario == "patch":  # version 1, then the kernel module's global rebound to version 2's helper, same launcher
    use_helper("v1")
    mod = load("elem")
    calls.append(call(mod.launch))
    sys.path.insert(0, str(HERE / "v2alias"))
    mod.bump = importlib.import_module("kb10_helper_v2").bump
    calls.append(call(mod.launch))
elif scenario == "dict_proc":  # one launcher from a closure dict {"d": arg}
    calls.append(call(load("closure").make_dict({"d": int(arg)})))
elif scenario == "dict_two":  # two launchers in one process, closure dicts d=1 then d=2
    mod = load("closure")
    calls.append(call(mod.make_dict({"d": 1})))
    calls.append(call(mod.make_dict({"d": 2})))
elif scenario == "dict_mutate":  # one launcher, its closure dict changed in place after the first call
    cfg = {"d": 1}
    launch = load("closure").make_dict(cfg)
    calls.append(call(launch))
    cfg["d"] = 2
    calls.append(call(launch))
elif scenario == "int_two":  # two launchers in one process, closure ints 1 then 2
    mod = load("closure")
    calls.append(call(mod.make_int(1)))
    calls.append(call(mod.make_int(2)))
print("PROBE " + json.dumps(calls))

"""One process of the probe. argv[1]: JSON list of steps; prints one line "KBPROBE <json>".
{"op": "store", "mode": m, "rows": r, "cols": c, "fresh": bool}: (fresh: new factory call) cfg set to this shape,
  Y prefilled with -1, launch, read back: count unwritten (-1) and wrong (neither -1 nor X) elements, first
  unwritten byte.
{"op": "add", "source": s, "w": w, "n": n, "fresh": bool}: cfg["w"] = w; Z prefilled with -1; grid n/(256 w);
  count elements unwritten and wrong."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
import torch
if len(sys.argv) > 2 and sys.argv[2] == "aklr":
    # AKLR's launch path: its launch cache (installed by FlyDSLBuilder / kb.load_dir) for modules named _aklr_flydsl_*
    import importlib.util
    from aklr.core.jit import flydsl_cache
    flydsl_cache.install()
    spec = importlib.util.spec_from_file_location("_aklr_flydsl_kb15probe", HERE / "kern.py")
    kern = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = kern
    spec.loader.exec_module(kern)
else:
    sys.path.insert(0, str(HERE))
    import kern

out = []
store = {}
add = {}
for step in json.loads(sys.argv[1]):
    if step["op"] == "store":
        mode, rows, cols = step["mode"], step["rows"], step["cols"]
        if step.get("fresh") or mode not in store:
            cfg = {}
            store[mode] = (kern.make_store(mode, cfg), cfg)
        launch, cfg = store[mode]
        cfg.update({"bytes": rows * cols * 4, "cols": cols})
        n = rows * cols
        x = torch.arange(n, dtype=torch.int32, device="cuda")
        # a guard after Y catches stores past its end
        yy = torch.full((n + 2 * 1024 * 1024,), -1, dtype=torch.int32, device="cuda")
        y = yy[:n]
        launch(x, y, rows, cols, step.get("nbytes", n * 4), torch.cuda.current_stream())
        torch.cuda.synchronize()
        un = (y == -1)
        wrong = (~un) & (y != x)
        first = int(un.nonzero()[0]) * 4 if bool(un.any()) else -1
        out.append({"rows": rows, "cols": cols, "bytes": n * 4, "unwritten": int(un.sum()), "wrong": int(wrong.sum()),
                    "first_unwritten_byte": first, "guard_written": int((yy[n:] != -1).sum())})
    else:
        src, w, n = step["source"], step["w"], step["n"]
        if step.get("fresh") or src not in add:
            cfg = {"w": w}
            add[src] = (kern.make_add(src, cfg), cfg)
        launch, cfg = add[src]
        cfg["w"] = w
        x = torch.arange(n, dtype=torch.int32, device="cuda")
        y = torch.full_like(x, 7)
        z = torch.full_like(x, -1)
        launch(x, y, z, n // (256 * w), torch.cuda.current_stream())
        torch.cuda.synchronize()
        un = (z == -1)
        out.append({"w": w, "unwritten": int(un.sum()), "wrong": int(((~un) & (z != x + 7)).sum())})
print("KBPROBE " + json.dumps(out))

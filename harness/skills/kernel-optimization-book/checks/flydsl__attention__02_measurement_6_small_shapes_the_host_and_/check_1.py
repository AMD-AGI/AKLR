"""flydsl/attention.md line 86, measurement §6 (E1):
"FlyDSL v0.3.2: call the object returned by `flyc.compile(...)` in hot loops and benchmarks. A direct call of a
`@flyc.jit` launcher re-binds the signature, re-checks captured globals and rebuilds the cache key on every call.
~31 us per call for an 8-argument vector-add launcher against 2.4-2.7 us for the compiled object (`torch.add`:
1.8-2.3 us); launchers with more arguments were not measured."

The statement is about HOST time per call, which kbcheck's graph timer (kernel time in a CUDA graph) cannot see.
Ruler built here: wall clock (time.perf_counter) of back-to-back calls, synchronised once at the end, divided by
the call count (E1's ruler); and a second mode with torch.cuda.synchronize() before every call (E1's parenthesis).
The card is held (kb.card) and every round is one kb.quiet() block, so the pad and the worker issue no GPU work
during readings; arm order is shuffled per round; rounds are paired. 16 rounds, one value per arm per round.
Axes: launcher argument count (5, 8, 16), call mode (back-to-back, sync each call). SIZE 4096 fp32.
"""
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb
import gc, os, random, tempfile, time
from pathlib import Path

META = {"order": "flydsl__attention__02_measurement_6_small_shapes_the_host_and_", "page": "flydsl/attention.md",
        "statements": [86]}
HERE = Path(__file__).resolve().parent
LINE = 86
SIZE = 4096
CALLS = {"jit": 40, "compiled": 2000, "torch": 2000}   # a direct jit call costs milliseconds on 0.5.0


def run():
    os.environ.setdefault("FLYDSL_RUNTIME_CACHE_DIR", tempfile.mkdtemp(prefix="kbcheck_flydsl_"))  # fresh cache, as E1
    import torch
    sys.path.insert(0, str(HERE / "vadd"))
    import flydsl
    import flydsl.compiler as flyc
    import launchers as L

    a, b = torch.randn(SIZE, device="cuda"), torch.randn(SIZE, device="cuda")
    out = torch.empty_like(a)
    s = torch.cuda.current_stream()
    argsets = {5: (L.launch5, (a, b, out, SIZE, s)),
               8: (L.launch8, (a, b, out, SIZE, 1, 2, 3, s)),
               16: (L.launch16, (a, b, out, SIZE, 1, 2, *range(8), s))}
    arms = {}
    for n, (fn, args) in argsets.items():
        compiled = flyc.compile(fn, *args)
        out.zero_(); compiled(*args); torch.cuda.synchronize()
        assert torch.equal(out, a + b), f"compiled {n}-arg launcher wrong"
        out.zero_(); fn(*args); torch.cuda.synchronize()
        assert torch.equal(out, a + b), f"jit {n}-arg launcher wrong"
        arms[(n, "back_to_back", "jit")] = lambda fn=fn, args=args: fn(*args)
        arms[(n, "back_to_back", "compiled")] = lambda c=compiled, args=args: c(*args)
    arms[(8, "back_to_back", "torch")] = lambda: torch.add(a, b, out=out)
    arms[(8, "back_to_back", "compiled_again")] = arms[(8, "back_to_back", "compiled")]   # control
    arms[(8, "sync_each", "jit")] = arms[(8, "back_to_back", "jit")]
    arms[(8, "sync_each", "compiled")] = arms[(8, "back_to_back", "compiled")]
    arms[(8, "sync_each", "torch")] = arms[(8, "back_to_back", "torch")]

    def reading(key):
        fn, mode = arms[key], key[1]
        n = CALLS["compiled" if key[2] == "compiled_again" else key[2]]
        if mode == "sync_each":
            n = min(n, 500)
            total = 0.0
            for _ in range(n):
                torch.cuda.synchronize()
                t = time.perf_counter(); fn(); total += time.perf_counter() - t
            torch.cuda.synchronize()
            return total / n * 1e6
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(n):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / n * 1e6

    keys = list(arms)
    got = {k: [] for k in keys}
    with kb.card():
        for k in keys:
            for _ in range(3):
                arms[k]()
        torch.cuda.synchronize()
        gc.disable()
        try:
            for index in range(-1, 16):
                with kb.quiet():
                    for k in random.Random(f"0:{index}").sample(keys, k=len(keys)):
                        v = reading(k)
                        if index >= 0:
                            got[k].append(v)
        finally:
            gc.enable()

    points = []
    names = {"jit": "direct @flyc.jit launcher call", "compiled": "object returned by flyc.compile",
             "torch": "torch.add(out=)", "compiled_again": "object returned by flyc.compile (again)"}
    for n in (5, 8, 16):
        place = {"op": "flydsl_launch_host", "args": n, "mode": "back_to_back", "size": SIZE,
                 "flydsl": flydsl.__version__}
        points.append(kb.point(place, got[(n, "back_to_back", "compiled")], got[(n, "back_to_back", "jit")],
                               labels=(names["compiled"], names["jit"]), claim="a", original=(n == 8), line=LINE))
        points.append(kb.value(place, got[(n, "back_to_back", "jit")], what="host us per direct jit call",
                               claimed=31.01 if n == 8 else None, original=(n == 8), line=LINE))
        points.append(kb.value(place, got[(n, "back_to_back", "compiled")], what="host us per compiled-object call",
                               claimed=2.70 if n == 8 else None, original=(n == 8), line=LINE))
    place = {"op": "flydsl_launch_host", "args": 8, "mode": "back_to_back", "size": SIZE, "flydsl": flydsl.__version__}
    points.append(kb.value(place, got[(8, "back_to_back", "torch")], what="host us per torch.add(out=) call",
                           claimed=2.34, original=True, line=LINE))
    points.append(kb.point(place, got[(8, "back_to_back", "torch")], got[(8, "back_to_back", "compiled")],
                           labels=(names["torch"], names["compiled"]), claim=None, original=True, line=LINE))
    points.append(kb.point(place, got[(8, "back_to_back", "compiled")], got[(8, "back_to_back", "compiled_again")],
                           labels=(names["compiled"], names["compiled_again"]), control=True, line=LINE))
    place = {"op": "flydsl_launch_host", "args": 8, "mode": "sync_each", "size": SIZE, "flydsl": flydsl.__version__}
    points.append(kb.point(place, got[(8, "sync_each", "compiled")], got[(8, "sync_each", "jit")],
                           labels=(names["compiled"], names["jit"]), claim="a", original=True, line=LINE))
    for arm, claimed in (("jit", 31.84), ("compiled", 2.38), ("torch", 1.81)):
        points.append(kb.value(place, got[(8, "sync_each", arm)], what=f"host us per {names[arm]} call, sync before each",
                               claimed=claimed, original=True, line=LINE))
    med = {k: sorted(v)[len(v) // 2] for k, v in got.items()}
    finding = ("FlyDSL %s, vector add SIZE 4096, host us per call back-to-back: direct jit %.0f/%.0f/%.0f, "
               "compiled object %.2f/%.2f/%.2f at 5/8/16 args; torch.add %.2f" % (
                   flydsl.__version__, med[(5, "back_to_back", "jit")], med[(8, "back_to_back", "jit")],
                   med[(16, "back_to_back", "jit")], med[(5, "back_to_back", "compiled")],
                   med[(8, "back_to_back", "compiled")], med[(16, "back_to_back", "compiled")],
                   med[(8, "back_to_back", "torch")]))
    return {"points": points, "finding": finding}

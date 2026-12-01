"""gemm/autotune.md § 5. Cache keys (no evidence ids cited):

line 158: "The key holds every input that changes the compiled code or the candidate list, and nothing else.
Never key on `id(tensor)`. A freed tensor's id is reused, so the cache returns another tensor's result. Turbo's
compiled-launch key is ... `(shape, stride, dtype)` per tensor ...; strides are in because the compile pins the
operand layout (FP8:2988-3005)."
line 169: "Build knobs that select a code path (tile order, store policy) must be in the key. Otherwise two
policies share one cache slot and silently run as one binary."

What is read (counts, not times; one timed control):
- 158: how often a new tensor of the same size gets the freed tensor's id() and data_ptr(), and how many calls of
  an id()-keyed / data_ptr()-keyed cache of a derived operand return another tensor's result; which argument
  properties FlyDSL's per-tensor cache signature (what AKLR's launch cache keys on) pins.
- 169: a FlyDSL copy kernel with a store-policy knob (0: y = x, 1: y = 2x), built four ways: knob read from a
  global with a functools cache keyed on n only / knob in the key / module-level @flyc.jit reading the global
  under AKLR's launch cache / knob as a Constexpr parameter; plus FlyDSL 0.5's own path (no launch cache).
  Reading: wrong output elements after the knob is switched 0 -> 1.
"""
import gc
import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__autotune__05_5_cache_keys", "page": "gemm/autotune.md", "statements": [158, 169]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
TRIALS = 50


def _id_reuse(torch):
    """Free a tensor, allocate another of the same size: how often its id / data_ptr is the freed one's."""
    same_id = same_ptr = 0
    for _ in range(TRIALS):
        t = torch.randn(1024, 7168, device="cuda", dtype=torch.bfloat16)
        i, p = id(t), t.data_ptr()
        del t
        u = torch.randn(1024, 7168, device="cuda", dtype=torch.bfloat16)
        same_id += id(u) == i
        same_ptr += u.data_ptr() == p
        del u
    return same_id, same_ptr


def _stale_results(torch, keyfn):
    """A cache of a derived operand (B transposed to K-major, as a prepack would) keyed by keyfn(b): out of TRIALS
    calls with a fresh weight each time (the previous one freed), how many return a result of another weight."""
    cache = {}
    wrong = 0
    a = torch.randn(16, 7168, device="cuda", dtype=torch.bfloat16)
    for _ in range(TRIALS):
        b = torch.randn(1024, 7168, device="cuda", dtype=torch.bfloat16)
        key = keyfn(b)
        if key not in cache:
            cache[key] = b.t().contiguous()
        got = a @ cache[key]
        want = a @ b.t()
        wrong += not torch.allclose(got, want, rtol=1e-2, atol=1e-1)
        del b, got, want
        cache = {k: v for k, v in cache.items()} if keyfn is not None else cache
        gc.collect()
    return wrong


def _signatures(torch):
    from flydsl.compiler import jit_function as J
    from flydsl.compiler.protocol import cache_signature

    base = torch.randn(64, 128, device="cuda")
    views = {"contiguous": base, "transposed": base.t(), "row pitch 256": torch.randn(64, 256, device="cuda")[:, :128],
             "other shape": torch.randn(32, 128, device="cuda"), "offset 1 element": torch.randn(64 * 128 + 1, device="cuda")[1:].view(64, 128)}
    sig = {}
    for name, t in views.items():
        ctor, _ = J.JitArgumentRegistry.get(type(t))
        sig[name] = cache_signature(ctor(t))
    return sig


def _knob(torch):
    import flydsl.expr as fx

    aklr = kb.load_dir(HERE / "knob")  # AKLR's package prefix: launch cache installed
    package = types.ModuleType("kbplain_knob")
    package.__path__ = [str(HERE / "knob")]
    sys.modules["kbplain_knob"] = package
    plain = importlib.import_module("kbplain_knob.kernel")  # FlyDSL 0.5's own path: traces every call
    n = aklr.N
    x = torch.randn(n, device="cuda")
    wrong = {}
    for policy in (0, 1):
        want = x * (1 + policy)
        stream = fx.Stream(torch.cuda.current_stream())
        for mod in (aklr, plain):
            mod.POLICY = policy
        outs = {}
        outs["functools cache keyed on n, knob read from a global"] = lambda y: aklr.call(aklr.build_unkeyed(n), x, y)
        outs["functools cache keyed on (n, knob)"] = lambda y: aklr.call(aklr.build_keyed(n, policy), x, y)
        outs["AKLR launch cache, knob read from a global"] = lambda y: aklr.launch_global(x, y, stream=stream)
        outs["AKLR launch cache, knob a Constexpr argument"] = lambda y: aklr.launch_constexpr(x, y, policy, stream=stream)
        outs["FlyDSL own path, knob read from a global"] = lambda y: plain.launch_global(x, y, stream=stream)
        for name, fn in outs.items():
            y = torch.empty_like(x)
            fn(y)
            torch.cuda.synchronize()
            wrong[(name, policy)] = int((y != want).sum().item())
    return wrong, n


def run():
    import torch

    points = []
    same_id, same_ptr = _id_reuse(torch)
    place = {"op": "cache_key", "what": "bf16 1024x7168 freed then reallocated", "trials": TRIALS}
    points.append(kb.value({**place, "key": "id(tensor)"}, [same_id], what="new tensor gets the freed id()", unit="count", line=158))
    points.append(kb.value({**place, "key": "data_ptr()"}, [same_ptr], what="new tensor gets the freed data_ptr()", unit="count", line=158))
    for key, fn in (("id(tensor)", id), ("data_ptr()", lambda b: b.data_ptr()),
                    ("(shape, stride, dtype)", lambda b: (tuple(b.shape), b.stride(), b.dtype))):
        points.append(kb.value({**place, "key": key, "cache": "derived operand (B to K-major)"},
                               [_stale_results(torch, fn)], what="calls returning another tensor's result",
                               unit="count", line=158))
    sig = _signatures(torch)
    distinct = len(set(sig.values()))
    points.append(kb.value({"op": "cache_key", "what": "FlyDSL tensor cache_signature of 5 fp32 2-D views",
                            "views": "contiguous, transposed, row pitch 256, other shape, offset 1 element"},
                           [distinct], what="distinct signatures", unit="count", line=158,
                           signatures={k: repr(v) for k, v in sig.items()}))
    wrong, n = _knob(torch)
    for (name, policy), count in wrong.items():
        points.append(kb.value({"op": "cache_key", "kernel": "FlyDSL copy, store policy knob", "n": n,
                                "path": name, "policy": policy}, [count],
                               what="wrong output elements (policy switched 0 then 1)", unit="count", line=169))
    # the ruler's floor: the delivered bf16 GEMM against itself
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 16}]))
    ring = kb.load_impl(TEMPLATE)
    for case in task.cases:
        m = int(kb._case_axes(case)["m"])
        times = kb.time_kernels(task, case, {"split-K ring": ring.run, "split-K ring again": ring.run})
        points.append(kb.point({"op": "gemm", "n": 1024, "k": 7168, "m": m}, times["split-K ring"],
                               times["split-K ring again"], labels=("split-K ring", "split-K ring again"),
                               control=True, line=158))
    stale_knob = wrong[("functools cache keyed on n, knob read from a global", 1)]
    return {"points": points, "finding": (
        f"id() reused {same_id}/{TRIALS}, data_ptr() {same_ptr}/{TRIALS} after free; FlyDSL signs {distinct} "
        f"distinct of 5 views (unit-stride dim and alignment pinned, shape and other strides dynamic); a knob "
        f"outside the key ran the stale binary on {stale_knob}/{n} elements under a functools cache and "
        f"{wrong[('AKLR launch cache, knob read from a global', 1)]}/{n} under AKLR's launch cache, "
        f"{wrong[('FlyDSL own path, knob read from a global', 1)]}/{n} on FlyDSL 0.5's own path")}

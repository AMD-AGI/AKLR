"""flydsl/gemm.md, autotune §6 The launch path.

line 477 (E3): "Call the `flyc.compile` object, not the `@flyc.jit` function. The jit call re-binds the signature,
rebuilds the cache key and re-checks globals on every launch: 180 us against 37 us for a fused MoE combine kernel's
~24-argument launch. Compile once per key with `_static_layout` (`flyc.from_torch_tensor` per tensor) so the object
does not re-read shapes and strides."

line 486 (E4): "A dispatch layer that calls the `@flyc.jit` closure pays its host cost on every call. ... host time
was 77.9 us per call; moving the entry to the compiled object cut it to 19.1 us and gained 6.5% on a six-shape score
that includes host time."

The kernels of E3/E4 (Primus-Turbo's MoE combine, gpt-oss grouped wgrad) are not on this machine. The relation is
measured on two delivered FlyDSL blockwise-scaled fp8 GEMMs (n4096 k1024 and n4096 k8192; 7- and 9-argument
launches), each copied under bw/ and bw8/ with one change: a module switch (LAUNCH_MODE) that routes every call after
the first through one of five launch paths (see _dispatch_mode in the kernel files):
  compiled     the CompiledFunction of flyc.compile, as delivered
  jit          the @flyc.jit function through AKLR's launch cache (bind the signature, build a key, look it up): on
               FlyDSL 0.5 this is the closest thing to the pre-0.5 jit call the statement describes
  jit_raw      FlyDSL 0.5's own JitFunction.__call__ (traces and lowers the function again on every call)
  static       a CompiledFunction built on flyc.from_torch_tensor wrappers, the tensors wrapped again each call
  (static_raw, an object built on wrappers and called with plain tensors, is left out: two of three runs with it
   ended in 'HW Exception ... GPU Hang'; the kernel files keep the mode, unused)
  static_once  the same object, wrappers kept per set of data pointers (made again only when one changes)

Three rulers:
  host   time for the Python call to return (the launch is asynchronous), mean of CALLS back-to-back calls, one
         reading per arm per round, arms shuffled per round, inside kbcheck's card + quiet block. Built here: the
         statements are about host time, which kbcheck's graph ruler leaves out.
  eager  the same back-to-back calls up to a torch.cuda.synchronize, per call: what an eager caller (E4's score,
         CUDA events around the public call) sees; weights stay warm in cache across the calls.
  graph  kbcheck.time_kernels (AKLR's ruler): kernel time in a CUDA graph, cache flushed.
"""
import gc
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__41_autotune_6_the_launch_path", "page": "flydsl/gemm.md", "statements": [477, 486]}

HERE = Path(__file__).resolve().parent
IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
KERNELS = {
    "k1024": (IMPLS + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k1024/ad38f325b185a922.json", HERE / "bw", 1024),
    "k8192": (IMPLS + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k8192/d9ecfacca235649e.json", HERE / "bw8", 8192),
}
PLACES = {"k1024": [16, 4096], "k8192": [16, 1024, 4096]}
ARMS = {"compiled": "run", "jit": "run_jit", "jit_raw": "run_jit_raw", "static": "run_static",
        "static_once": "run_static_once"}
LABELS = {
    "compiled": "flyc.compile object",
    "jit": "@flyc.jit call via bind+key cache",
    "jit_raw": "@flyc.jit call, FlyDSL 0.5 retrace",
    "static": "compile object, from_torch_tensor per call",
    "static_once": "compile object, from_torch_tensor cached per buffers",
    "static_raw": "compile object built on from_torch_tensor, called with tensors",
}
CALLS = 100
RAW_CALLS = 2
ROUNDS = 16


def host_rounds(fns, rounds=ROUNDS):
    """{arm: (host_us_per_call list, eager_us_per_call list)} paired by round."""
    import torch

    host = {name: [] for name in fns}
    eager = {name: [] for name in fns}
    with kb.card():
        for fn in fns.values():
            for _ in range(3):
                fn()
        torch.cuda.synchronize()
        was = gc.isenabled()
        gc.disable()
        try:
            for index in range(-1, rounds):
                with kb.quiet():
                    for name in random.Random(f"host:{index}").sample(list(fns), k=len(fns)):
                        fn = fns[name]
                        calls = RAW_CALLS if name.startswith("jit_raw") else CALLS
                        torch.cuda.synchronize()
                        t0 = time.perf_counter_ns()
                        for _ in range(calls):
                            fn()
                        t1 = time.perf_counter_ns()
                        torch.cuda.synchronize()
                        t2 = time.perf_counter_ns()
                        if index >= 0:
                            host[name].append((t1 - t0) / calls / 1000.0)
                            eager[name].append((t2 - t0) / calls / 1000.0)
        finally:
            if was:
                gc.enable()
    return {name: (host[name], eager[name]) for name in fns}


def run():
    points = []
    notes = []
    for kname, (template, folder, k) in KERNELS.items():
        mod = kb.load_dir(folder)
        task = kb.Task(kb.schema_text(template, workloads=[{"m": m} for m in PLACES[kname]]))
        for case in task.cases:
            m = int(kb._case_axes(case)["m"])
            place = {"op": "gemm_a8w8_blockwise_scaled", "n": 4096, "k": k, "m": m}
            ref = kb.accuracy(task, mod.run, case)["out"]["snr_db"]
            for arm, entry in ARMS.items():
                snr = kb.accuracy(task, getattr(mod, entry), case)["out"]["snr_db"]
                if not snr >= min(ref, 60.0):
                    raise RuntimeError(f"{case} {arm}: SNR {snr} dB under the delivered path's {ref} dB")
            notes.append(f"{kname} {case}: every arm SNR >= delivered {ref:.1f} dB")
            call = task.kernel_call(case)
            fns = {arm: (lambda f=getattr(mod, entry): f(**call)) for arm, entry in ARMS.items()}
            if kname == "k1024" and m == 16:
                fns["compiled_2"] = fns["compiled"]
            r = host_rounds(fns)
            H = {arm: kb._at_case(v[0], case) for arm, v in r.items()}
            E = {arm: kb._at_case(v[1], case) for arm, v in r.items()}

            def cmp(a, b, ruler, line, claim, rd, **extra):
                points.append(kb.point({**place, "ruler": ruler}, rd[a], rd[b], labels=(LABELS[a], LABELS[b]),
                                       claim=claim, line=line, original=False, **extra))

            # line 477: host time of the launch, compiled object against the jit call
            cmp("compiled", "jit", "host", 477, "a", H)
            cmp("compiled", "jit_raw", "host", 477, "a", H)
            # line 477's second sentence: static-layout wrappers make the object cheaper to call
            cmp("static", "compiled", "host", 477, "a", H)
            cmp("static_once", "compiled", "host", 477, "a", H)
            for arm in ("compiled", "jit", "jit_raw", "static"):
                points.append(kb.value({**place, "ruler": "host"}, H[arm], what=f"host us per call, {LABELS[arm]}",
                                       line=477))
            # line 486: a caller whose time includes host time (eager back-to-back stream)
            cmp("compiled", "jit", "eager", 486, "a", E)
            cmp("compiled", "jit_raw", "eager", 486, "a", E)
            if "compiled_2" in fns:
                points.append(kb.point({**place, "ruler": "host"}, H["compiled"], H["compiled_2"],
                                       labels=(LABELS["compiled"], LABELS["compiled"] + " (again)"),
                                       control=True, line=477))
                points.append(kb.point({**place, "ruler": "eager"}, E["compiled"], E["compiled_2"],
                                       labels=(LABELS["compiled"], LABELS["compiled"] + " (again)"),
                                       control=True, line=486))
            # the section's premise: on the graph ruler the launch path costs nothing
            times = kb.time_kernels(task, case, {"compiled": mod.run, "jit": mod.run_jit, "compiled_2": mod.run})
            points.append(kb.point({**place, "ruler": "graph"}, times["compiled"], times["jit"],
                                   labels=(LABELS["compiled"], LABELS["jit"]), claim="tie", line=477))
            if kname == "k1024" and m == 16:
                points.append(kb.point({**place, "ruler": "graph"}, times["compiled"], times["compiled_2"],
                                       labels=(LABELS["compiled"], LABELS["compiled"] + " (again)"),
                                       control=True, line=477))
    return {"points": points, "finding": "host cost per launch: compiled object vs @flyc.jit call (bind+key cache "
            "and FlyDSL 0.5 retrace), static-layout wrappers, and whether it shows in an eager stream; "
            + "; ".join(notes)}

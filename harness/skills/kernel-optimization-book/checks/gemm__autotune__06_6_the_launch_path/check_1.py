"""gemm/autotune.md line 179 (section 6, the launch path; unmarked, no evidence):
"Under CUDA-graph capture: no timing. A race cannot time inside capture, so fall back to the static heuristic
configuration. Warm up and synchronize the kernel with the same compile-time key before capture starts."

Tested here:
 1. a race cannot time inside capture: an event pair recorded around a kernel and synchronized inside
    torch.cuda.graph capture (what any timing race does) -> does it raise?  (functional value, 1 = raised)
 2. a library path whose first call happens inside capture: aiter's bf16 baseline GEMM (hipBLASLt) never called
    in the process, first called inside capture -> does the capture fail?  (functional value, 1 = failed)
 3. a delivered FlyDSL kernel whose first call (trace, compile/load, AKLR launch cache entry) happens inside
    capture: does the capture succeed, is the replayed output right (SNR against the baseline), and does the
    object built inside capture read slower on AKLR's graph ruler than one warmed before capture?
"""
import os, sys, tempfile, time
# an empty FlyDSL compile cache: the kernel's first call inside capture is a full trace and compile, not a load
os.environ["FLYDSL_RUNTIME_CACHE_DIR"] = CACHE = tempfile.mkdtemp(prefix="kbcap_flydsl_cache_")
sys.path.insert(0, "/exp")
import math
import kbcheck as kb

META = {"order": "gemm__autotune__06_6_the_launch_path", "page": "gemm/autotune.md", "statements": [179]}

BF16 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
A8W8 = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k4096/"
        "78e6bbcadf087b68.json")


def fresh(template):
    """The delivered kernel's sources under a package of its own: a launch cache no other arm has filled."""
    return kb.load_dir(kb.unpack_impl(template, tempfile.mkdtemp(prefix="kbcap_")))


def snr(task, case, call, reference):
    import torch
    out = []
    for name in task.output_names():
        got = call.get(name)
        want = reference[name] if hasattr(reference, "keys") else reference
        a, b = got.double().flatten(), want.double().flatten()
        noise, signal = float(((a - b) ** 2).sum()), float((b * b).sum())
        out.append(math.inf if noise == 0 else 10 * math.log10(signal / noise))
    return min(out)


def built_in_capture(task, case, template):
    """A run whose first call happens inside a torch.cuda.graph capture; after one replay, later calls go to
    the launch cache entry that capture made."""
    import torch
    kernel = fresh(template)
    call = task.kernel_call(case)
    with kb.card():
        reference = task.contract.baseline.baseline(**task.api_call(case))
        for value in call.values():
            if torch.is_tensor(value) and value.is_floating_point() and value.data_ptr() == call.get("out", value).data_ptr():
                value.fill_(float("nan"))
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        files, began = len(os.listdir(CACHE)), time.perf_counter()
        with torch.cuda.graph(graph):
            kernel.run(**call)
        built = (time.perf_counter() - began, len(os.listdir(CACHE)) - files)
        graph.replay()
        torch.cuda.synchronize()
        quality = snr(task, case, call, reference)
    return kernel, call, quality, built


def run():
    import torch
    points = []
    place0 = {"op": "gemm", "n": 1024, "k": 7168, "dtype": "bf16"}

    # 1 and 2 in a child process: a failed capture leaves torch's RNG in capture state for the rest of a process
    import json, os, subprocess
    with kb.card():
        child = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "capture_probes.py")], capture_output=True, text=True, timeout=300)
    probes = json.loads(child.stdout.strip().splitlines()[-1])
    points.append(kb.value({**place0, "probe": "event pair + synchronize inside capture"}, [probes["event"][0]],
                           what="race timing inside capture raised (1 = yes)", claimed=1.0, unit="bool",
                           line=179, original=True, error=probes["event"][1]))
    points.append(kb.value({**place0, "m": 64, "probe": "torch linear (hipBLASLt) first called inside capture"},
                           [probes["library"][0]], what="capture of a cold library GEMM failed (1 = yes)",
                           claimed=1.0, unit="bool", line=179, error=probes["library"][1]))
    points.append(kb.value({**place0, "m": 64, "probe": "torch linear (hipBLASLt) warmed, then captured"},
                           [1.0 - probes["library_warm"][0]], what="capture of a warmed library GEMM succeeded (1 = yes)",
                           claimed=1.0, unit="bool", line=179, error=probes["library_warm"][1]))

    # 3. delivered FlyDSL kernels: built inside capture against warmed before capture
    finding = []
    for template, axes, workloads in ((BF16, {}, [{"m": 1}, {"m": 16}, {"m": 128}]),
                                      (A8W8, {}, [{"m": 256}, {"m": 4096}])):
        task = kb.Task(kb.schema_text(template, workloads=workloads))
        for case in task.cases:
            at = kb._case_axes(case)
            place = {"op": "gemm", **{k: int(v) for k, v in at.items()},
                     "n": 1024 if template == BF16 else 4096, "k": 7168 if template == BF16 else 4096,
                     "dtype": "bf16" if template == BF16 else "a8w8 blockwise"}
            cold, cold_call, quality, built = built_in_capture(task, case, template)
            warm = fresh(template)
            own = kb.accuracy(task, warm.run, case)
            own_snr = min(r.get("snr_db", -math.inf) for r in own.values())
            points.append(kb.value({**place, "probe": "first call inside capture, replay output"}, [quality],
                                   what="SNR dB of replayed output, kernel built inside capture", unit="dB",
                                   claimed=own_snr, tolerance_pct=5.0, line=179,
                                   capture_host_seconds=built[0], cache_files_written=built[1]))
            # the cold arm on its own call (its graph's tensors), timed on the same ruler
            arms = {"built before capture": lambda: warm.run(**cold_call),
                    "built inside a capture": lambda: cold.run(**cold_call)}
            if case == task.cases[0] and template == BF16:
                arms["built before capture (control)"] = lambda: warm.run(**cold_call)
            times = kb.time_arms(task, arms, rounds=16)
            got = {k: kb._at_case(v, case) for k, v in times.items()}
            points.append(kb.point(place, got["built before capture"], got["built inside a capture"],
                                   labels=("built and warmed before capture", "first built inside a capture"),
                                   claim="a", line=179))
            if "built before capture (control)" in got:
                points.append(kb.point(place, got["built before capture"], got["built before capture (control)"],
                                       labels=("built before capture", "built before capture (control)"),
                                       control=True, line=179))
            finding.append(f"{case} snr {quality:.1f}/{own_snr:.1f} built in capture {built[0]:.1f}s, {built[1]} artifacts")
    return {"points": points, "finding": "; ".join(finding)}

"""gemm/correctness.md, section "2. Call twice; compare from the second call", line 84 (evidence E2):

"*(field, E2)* A kernel was clean on its first call after compilation (55.54 dB) and 33 dB from the second call
on, with different elements wrong on each call. The harness scored the first call, so the race stayed hidden.
Every gate calls the kernel at least twice and checks the second and later results. Work that depends on a first
call (atomic counters, semaphores, lazily initialized workspaces) must be warmed before a probe starts counting."

E2's kernel (gpt-oss dense MXFP4 training GEMM, _ROWSPLIT path, K=2944) is in no repository here. The general
relation is measured on the delivered GEMMs here that carry exactly the first-call state the statement names:
a launch-tagged per-tile arrival counter (split-K, two kernels) and a per-call zeroed semaphore. In a fresh process
each kernel is built, then called 8 times on the same inputs with its outputs filled with NaN before each call:
SNR of call 0 (the first after build) against calls 1-7, and how many of calls 2-7 differ bitwise from call 1.
"""
import math
import sys; sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__correctness__02_2_call_twice_compare_from_the_second_cal", "page": "gemm/correctness.md",
        "statements": [84]}

IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
KERNELS = [  # (template, structure, workloads)
    (IMPLS + "gemm_n1536_k7168/748c8196724951da.json", "split-K, launch-tagged tile counter, last arrival sums",
     [{"m": 80}, {"m": 336}]),
    (IMPLS + "gemm_n64_k7168/4db5d8bda3241609.json", "split-K 8, launch-tagged counter reset by CAS",
     [{"m": 1024}, {"m": 2048}]),
    (IMPLS + "gemm_a8w8_blockwise_scaled_b_shuffled_n4096_k8192/d9ecfacca235649e.json",
     "a8w8 blockwise, split-K semaphore zeroed per call", [{"m": 16}, {"m": 512}]),
]
CALLS = 8
HERE = __import__("pathlib").Path(__file__).resolve().parent
# positive control: the n64 kernel's split-K 8 fold with the launch tag removed and its workspace zeroed once and
# kept (a lazily initialized workspace): its counter is right only on the first call
VARIANT = (IMPLS + "gemm_n64_k7168/4db5d8bda3241609.json", "first_call_counter",
           "split-K 8, untagged counter in a workspace zeroed once (positive control)", [{"m": 1024}, {"m": 2048}])


def _snr(got, ref):
    a, b = got.double().flatten(), ref.double().flatten()
    finite = (a == a) & (b == b) & a.abs().lt(float("inf")) & b.abs().lt(float("inf"))
    bad = int((~finite).sum())
    d = a[finite] - b[finite]
    noise, signal = float((d * d).sum()), float((b[finite] ** 2).sum())
    snr = 200.0 if noise == 0 else 10 * math.log10(signal / noise)
    return min(snr, 200.0) if bad == 0 else -1.0  # -1: a NaN or inf survived (an element never written)


def _bits(t):  # bitwise: NaN equals NaN of the same pattern
    return t.contiguous().view(-1).view(__import__("torch").uint8)


def run():
    import torch
    points, notes = [], []
    control = None
    arms = [(t, None, st, w) for t, st, w in KERNELS] + [VARIANT]
    for template, folder, structure, workloads in arms:
        task = kb.Task(kb.schema_text(template, workloads=workloads))
        # built fresh in this process: its first call compiles
        kernel = kb.load_impl(template) if folder is None else kb.load_dir(HERE / folder)
        out_name = task.output_names()[0]
        for case in task.cases:
            axes = kb._case_axes(case)
            place = {"op": task.contract.contract_id if hasattr(task.contract, "contract_id") else "gemm",
                     "kernel": folder or template.split("flydsl/")[1], "structure": structure,
                     **{k: int(v) if isinstance(v, float) and v.is_integer() else v for k, v in axes.items()}}
            with kb.card():
                ref = task.contract.baseline.baseline(**task.api_call(case))
                ref = ref[out_name] if hasattr(ref, "keys") else ref
                call = task.kernel_call(case)
                outs, snrs = [], []
                for i in range(CALLS):
                    call[out_name].fill_(float("nan"))
                    torch.cuda.synchronize()
                    returned = kernel.run(**call)
                    torch.cuda.synchronize()
                    got = call[out_name] if call.get(out_name) is not None else returned[out_name]
                    outs.append(got.clone())
                    snrs.append(_snr(got, ref))
            differ = sum(int(not torch.equal(_bits(outs[i]), _bits(outs[1])))
                         for i in range(2, CALLS))
            first_vs_second = int(not torch.equal(_bits(outs[0]), _bits(outs[1])))
            points.append(kb.value(place, [snrs[0]], what="SNR dB of call 0 (first after build)", unit="dB",
                                   line=84))
            points.append(kb.value(place, snrs[1:], what="SNR dB of calls 1-7", unit="dB", line=84))
            points.append(kb.value(place, [float(differ)], what="calls 2-7 not bitwise equal to call 1",
                                   unit="calls", line=84))
            points.append(kb.value(place, [float(first_vs_second)], what="call 0 not bitwise equal to call 1",
                                   unit="calls", line=84))
            notes.append(f"{place['kernel']} {case}: snr {['%.1f' % s for s in snrs]}, call0!=call1 "
                         f"{first_vs_second}, later differ {differ}")
            if control is None and folder is None:
                control = (task, case, kernel, place)
    task, case, kernel, place = control
    t = kb.time_kernels(task, case, {"x": kernel.run, "y": kernel.run})
    points.append(kb.point(place, t["x"], t["y"], labels=("delivered kernel", "same kernel again"),
                           control=True, line=84))
    print("\n".join(notes))
    worst = min(p["median"] for p in points if p.get("what") == "SNR dB of calls 1-7" and "positive" not in
                p["place"]["structure"])
    return {"points": points, "finding": "; ".join(notes) + f"; worst median SNR of calls 1-7 {worst:.1f} dB"}

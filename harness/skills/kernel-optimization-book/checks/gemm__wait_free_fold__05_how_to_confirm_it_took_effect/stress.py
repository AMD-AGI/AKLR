"""The stress test of check_1.py, run in its own process without AKLR's kernel tracer: the tracer's queue
intercept drops a stream's CU mask. Prints one JSON line of points."""
import ctypes
import json
import os
import sys
os.environ["KBCHECK_NO_TRACER"] = "1"
sys.path.insert(0, "/exp")
import kbcheck as kb
import torch



IMPLS = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
# (path, n, k, m values on the split-K path, fold form)
KERNELS = [
    ("gemm_n6144_k16384/83ba6c53658c6b24.json", 6144, 16384, [256, 512], "counter, compare-and-swap retry, last arriver folds"),
    ("gemm_n6144_k16384/bcdd859c59f09017.json", 6144, 16384, [128], "counter, last arriver folds"),
    ("gemm_n2048_k7168/2a721151661b6ac1.json", 2048, 7168, [64], "launch-tagged per-(tile, wave) slots"),
    ("gemm_n384_k7168/f6d4b839f507a44f.json", 384, 7168, [256], "launch-tagged per-element slots"),
    ("gemm_n256_k6144/e144986609f2bd34.json", 256, 6144, [512], "two-split exchange arrival"),
    ("gemm_n64_k4096/1ceb094e60e8e93a.json", 64, 4096, [4096], "reset-then-add launch-tagged counter"),
    # the A/B kernels of /shared/ab_kernels (copied beside this check), at a shape no delivered kernel has
    ("p1A", 896, 7168, [64, 128], "p1A: tagged slots, splits of a tile on one XCD (m 64); counter, one folder (m 128)"),
    ("p1A_fold4", 896, 7168, [128], "p1A FOLD 4: counter, then the folder re-reads partner slots with s_sleep until tagged"),
    ("p1B", 896, 7168, [64], "p1B: every split reads its partners' 32-bit tags, device scope"),
]
HERE = os.path.dirname(os.path.abspath(__file__))
P1 = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
TRIES = 3
CUS = 256

torch.zeros(1, device="cuda")
# the HIP runtime torch itself has loaded (a system libamdhip64 is another runtime, and its streams are invalid here)
_hip = ctypes.CDLL([l.split()[-1] for l in open("/proc/self/maps") if "libamdhip64" in l][0])


def mask_took(streams):
    """Whether the masks act: the time of one large matmul on each masked stream against the full GPU (events,
    a sanity check of the mask only; no statement is timed with it)."""
    x = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    out = {}
    for name, s in [("full", torch.cuda.Stream())] + [(f"{c} CUs", st) for c, st in streams.items()]:
        with torch.cuda.stream(s):
            x @ x
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(s)
            x @ x
            e1.record(s)
        torch.cuda.synchronize()
        out[name] = round(e0.elapsed_time(e1), 3)
    return out


def masked_stream(n_cus):
    mask = (ctypes.c_uint32 * (CUS // 32))()
    for cu in range(n_cus):
        mask[cu // 32] |= 1 << (cu % 32)
    handle = ctypes.c_void_p()
    err = _hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), ctypes.c_uint32(CUS // 32), mask)
    assert err == 0, f"hipExtStreamCreateWithCUMask: {err}"
    return torch.cuda.ExternalStream(handle.value)


def call(kernel, a, b):
    out = torch.full((a.shape[0], b.shape[0]), float("nan"), dtype=torch.bfloat16, device="cuda")
    kernel.run(a=a, b=b, trans_b=True, bias=None, out_dtype=torch.bfloat16, out=out)
    return out


def bad(out, ref):
    differ = ~((out == ref) | (torch.isnan(out) & torch.isnan(ref)))
    return int(differ.sum().item()) + int((~torch.isfinite(out)).sum().item()), int(torch.isnan(out).sum().item())


def run():
    points = []
    streams = {16: masked_stream(16), 64: masked_stream(64)}
    other = torch.cuda.Stream()
    lines = []
    sanity = mask_took(streams)
    lines.append(f"8192^3 bf16 matmul ms per stream (mask sanity): {sanity}")
    for rel, n, k, ms, form in KERNELS:
        if rel.endswith(".json"):
            kernel = kb.load_impl(IMPLS + rel)
            task = kb.Task(kb.schema_text(IMPLS + rel, workloads=[{"m": m} for m in ms]))
        else:
            kernel = kb.load_dir(os.path.join(HERE, rel))
            task = kb.Task(kb.schema_text(P1, axes={"n": n, "k": k}, workloads=[{"m": m} for m in ms]))
        for m in ms:
            acc = kb.accuracy(task, kernel.run, f"m={m}")
            g = torch.Generator(device="cuda").manual_seed(1000 + m)
            a = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
            b = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g) / 16
            a2 = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
            ref = call(kernel, a, b)
            torch.cuda.synchronize()
            ref2 = call(kernel, a2, b)
            torch.cuda.synchronize()
            fin = bool(torch.isfinite(ref.float()).all())
            # the same call alone again: is the kernel deterministic at all (the control of this ruler)
            again = [bad(call(kernel, a, b), ref)[0] for _ in range(TRIES)]
            torch.cuda.synchronize()
            place = {"op": "gemm", "n": n, "k": k, "m": m, "fold": form, "kernel": rel}
            points.append(kb.value({**place, "stream": "full GPU, alone, repeated"}, again,
                                   what="elements differing from the call alone (expected 0)", claimed=None, unit="elements",
                                   line=226, control=True))
            for cus, s in streams.items():
                for beside in (False, True):
                    counts, nans = [], 0
                    for _ in range(TRIES):
                        with torch.cuda.stream(s):
                            out = call(kernel, a, b)
                        if beside:
                            with torch.cuda.stream(other):
                                out2 = call(kernel, a2, b)
                        torch.cuda.synchronize()
                        c, nn = bad(out, ref)
                        if beside:
                            c2, nn2 = bad(out2, ref2)
                            c, nn = c + c2, nn + nn2
                        counts.append(c)
                        nans += nn
                    cond = f"{cus} CUs" + (", a second call beside it on a full-GPU stream" if beside else "")
                    points.append(kb.value({**place, "stream": cond}, counts,
                                           what="elements differing from the call alone or non-finite (the statement: 0)",
                                           claimed=None, unit="elements", line=226, original=(n == 6144 and m in (256, 512)),
                                           nan=nans))
                    lines.append(f"{rel} m={m} {cond}: bad={counts} nan={nans}")
            lines.append(f"{rel} m={m} accuracy={acc} finite_ref={fin} repeat={again}")
    print("\n".join(lines))
    worst = max(max(p["measured"]) for p in points)
    return {"points": points, "mask_sanity_ms": sanity, "log": lines, "finding": f"six delivered wait-free folds, 16/64-CU masked streams and a concurrent "
                                         f"call: worst count of differing or non-finite elements {worst}"}


if __name__ == "__main__":
    print("RESULT " + json.dumps(run()))

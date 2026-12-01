"""gemm/wait_free_fold.md, § How to write it: correctness of the launch-tagged arrival forms.

Line 60 (E12): "Or reset a stale word, then add (bf16 GEMM N=64, K=4096, m=4096, split 4). ... With the reset disabled
the output held 262,144 NaN within 40 calls; with the scratch prefilled with random words before each of 40 calls
alternating two inputs, every output was bitwise equal to the clean one."
Line 90 (E3): "Not this: an owner split that polls a flag or its partners' planes until they are published. On a
stream limited to part of the CUs the partners may not be running, and such a fold wrote NaN." -- only the
wait-free half is measured here (no polling fold exists among the kernels on this machine): the delivered wait-free
folds on CU-masked streams, against the same call on the full GPU.

A polling fold built here (n256_spin: the delivered N=256 kernel at split 2 with the exchange replaced by "store my
tag, poll the partner's word until it holds the tag, give up after 16384 polls, fold") is run beside them.

Not timings: each value is a count of output elements over calls. The scratch (`torch.empty` inside the kernel's
run) is replaced, through the kernel module's `torch` name, by a buffer filled with random bytes before each call;
the output is filled with NaN before each call so an unwritten tile shows. "Clean" = the same kernel's output with a
zeroed scratch on the full GPU.
"""
import ctypes
import json
import os
import subprocess
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import torch
import kbcheck as kb

META = {"order": "gemm__wait_free_fold__01_how_to_write_it", "page": "gemm/wait_free_fold.md", "statements": [60, 90]}
HERE = Path(__file__).resolve().parent
T = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
I = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
CALLS = 40


class _Scratch:
    """Stands in for the kernel module's `torch`: `empty` returns a buffer filled per `mode` ('random' or 'zero')."""
    def __init__(self):
        self.mode = "zero"

    def __getattr__(self, name):
        return getattr(torch, name)

    def empty(self, *args, **kwargs):
        t = torch.empty(*args, **kwargs)
        raw = t.view(torch.uint8)
        if self.mode == "random":
            raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8, device=raw.device))
        else:
            raw.zero_()
        return t


def _load(spec):
    mod = kb.load_impl(I + spec[1:] + ".json") if spec.startswith("@") else kb.load_dir(HERE / spec)
    mod.torch = _Scratch()
    return mod


def _masked_stream(n_cus):
    torch.zeros(1, device="cuda")  # torch's context first
    # the HIP runtime torch loaded (torch may bundle its own copy; another copy has another context)
    lib = next((line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line), "libamdhip64.so")
    hip = ctypes.CDLL(lib)
    words = [0] * 8
    for cu in range(n_cus):
        words[cu // 32] |= 1 << (cu % 32)
    arr = (ctypes.c_uint32 * 8)(*words)
    handle = ctypes.c_void_p()
    assert hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), 8, arr) == 0
    return torch.cuda.ExternalStream(handle.value)


def _calls(mod, task, case, mode, stream=None, clean_mod=None):
    """CALLS calls alternating two input sets; per call the elements not bitwise equal to clean, and the NaN.
    Clean: `clean_mod` (default `mod`) with a zeroed scratch on the full GPU."""
    inputs = [task.kernel_call(case) for _ in range(2)]
    mod.torch.mode = "zero"
    clean_mod = clean_mod or mod
    clean_mod.torch.mode = "zero"
    clean = []
    for call in inputs:
        call["out"].fill_(float("nan"))
        clean_mod.run(**call)
        torch.cuda.synchronize()
        clean.append(call["out"].clone())
    mod.torch.mode = mode
    diff, nans = [], []
    for i in range(CALLS):
        call = inputs[i % 2]
        call["out"].fill_(float("nan"))
        torch.cuda.synchronize()
        if stream is None:
            mod.run(**call)
        else:
            with torch.cuda.stream(stream):
                mod.run(**call)
            stream.synchronize()
        torch.cuda.synchronize()
        out = call["out"]
        diff.append(float((out.view(torch.int16) != clean[i % 2].view(torch.int16)).sum()))
        nans.append(float(torch.isnan(out).sum()))
    return diff, nans


def run():
    points, notes = [], []
    kb.take_gpu()
    jobs = [  # (n, k, m, kernel, label, arrival, statement)
        (64, 4096, 4096, "@gemm_n64_k4096/1ceb094e60e8e93a", "reset-then-add (delivered)", "split 4 reset-then-add", 60),
        (64, 4096, 4096, "n64_noreset", "reset disabled (control build; clean = delivered)", "split 4 add only", 60),
        (2048, 7168, 56, "@gemm_n2048_k7168/7e5f4576d129c6d7", "reset-then-add per (tile, wave)", "split 4 reset-then-add", 60),
        (256, 6144, 512, "@gemm_n256_k6144/e144986609f2bd34", "exchange per wave + sentinel", "split 2 exchange", 60),
        (256, 6144, 1024, "@gemm_n256_k6144/e144986609f2bd34", "tagged CAS chain", "split 4 CAS chain", 60),
    ]
    for n, k, m, spec, label, arrival, line in jobs:
        task = kb.Task(kb.schema_text(T, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        mod = _load(spec)
        clean_mod = _load("@gemm_n64_k4096/1ceb094e60e8e93a") if spec == "n64_noreset" else None
        diff, nans = _calls(mod, task, f"m={m}", "random", clean_mod=clean_mod)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "arrival": arrival, "kernel": label,
                 "scratch": "random bytes before each call", "stream": "full GPU"}
        points.append(kb.value(place, diff, what="output elements not bitwise equal to clean, per call", unit="elements",
                               claimed=None, original=(n, m) == (64, 4096), line=line, nan_per_call=nans))
        notes.append(f"{label} n={n} m={m}: calls with any mismatch {sum(d > 0 for d in diff)}/{CALLS}, "
                     f"max NaN in a call {max(nans)}, first bad call {next((i for i, d in enumerate(diff) if d), None)}")
    # AKLR's kernel tracer (imported with kbcheck) runs every queue through an intercept queue that drops the CU mask,
    # so the CU-masked calls run in a child process without it; this process keeps the card meanwhile
    env = dict(os.environ, KBCHECK_NO_TRACER="1")
    child = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--masked"], env=env, capture_output=True,
                           text=True, timeout=600)
    got = json.loads(child.stdout.strip().splitlines()[-1])
    points += got["points"]
    notes += got["notes"]
    return {"points": points, "finding": "launch-tagged arrival forms under random scratch and CU-masked streams",
            "notes": notes}


def _masked_mask_probe(stream):
    """Wall time of 20 bf16 matmuls 8192^3 on the stream against the default stream: >1.5 means the mask holds."""
    import time
    a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
    def go(s):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.cuda.stream(s):
            for _ in range(20):
                a @ a
        torch.cuda.synchronize(); return time.perf_counter() - t0
    go(torch.cuda.current_stream()); go(stream)
    return go(stream) / go(torch.cuda.current_stream())


def run_masked():
    points, notes = [], []
    for n_cus in (4, 64, 128):
        stream = _masked_stream(n_cus)
        notes.append(f'mask probe {n_cus} CUs: masked/full wall time of a large matmul = {_masked_mask_probe(stream):.2f}')
        for n, k, m, spec, label, arrival in [
                (256, 6144, 512, "n256_spin", "POLLING fold (check arm: the owner split polls the partner's tag word, give up after 16384 polls)", "split 2 tag + poll"),
                (256, 6144, 512, "n256_spin_splitmajor", "POLLING fold, split-major order (partner half the grid away; give up after 4096 polls)", "split 2 tag + poll"),
                (256, 6144, 512, "n256_poll_never", "POLL THAT NEVER SUCCEEDS (control: 4096 polls of an unused word, then fold)", "split 2 tag + poll"),
                (256, 6144, 512, "@gemm_n256_k6144/e144986609f2bd34", "exchange per wave + sentinel", "split 2 exchange"),
                (256, 6144, 1024, "@gemm_n256_k6144/e144986609f2bd34", "tagged CAS chain", "split 4 CAS chain"),
                (64, 4096, 4096, "@gemm_n64_k4096/1ceb094e60e8e93a", "reset-then-add", "split 4 reset-then-add"),
                (2048, 7168, 56, "@gemm_n2048_k7168/7e5f4576d129c6d7", "reset-then-add per (tile, wave)", "split 4 reset-then-add")]:
            task = kb.Task(kb.schema_text(T, axes={"n": n, "k": k}, workloads=[{"m": m}]))
            mod = _load(spec)
            clean_mod = _load("@gemm_n256_k6144/e144986609f2bd34") if spec.startswith("n256_") else None
            diff, nans = _calls(mod, task, f"m={m}", "random", stream=stream, clean_mod=clean_mod)
            place = {"op": "gemm", "n": n, "k": k, "m": m, "arrival": arrival,
                     "kernel": label if spec.startswith("n256_") else label + " (wait-free)",
                     "scratch": "random bytes before each call", "stream": f"CU mask {n_cus} of 256 CUs"}
            points.append(kb.value(place, diff, what="output elements not bitwise equal to the full-GPU clean call, per call",
                                   unit="elements", expected="0 for a correct fold", line=90, nan_per_call=nans))
            notes.append(f"{label} n={n} m={m} on {n_cus} CUs: calls with any mismatch {sum(d > 0 for d in diff)}/{CALLS}, max NaN {max(nans)}")
    return {"points": points, "notes": notes}


if __name__ == "__main__" and "--masked" in sys.argv:
    print(json.dumps(run_masked()))

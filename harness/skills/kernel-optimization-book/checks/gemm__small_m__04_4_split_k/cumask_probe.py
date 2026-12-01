"""Run by check_6.py in its own process, without AKLR's kernel tracer (the tracer's queue intercept drops a
stream's CU mask). Calls one split-K kernel on streams limited to part of the CUs and on the whole device, and
prints JSON: per mask, calls whose output differs from the reference by more than the kernel's own split-K
rounding allows, calls with NaN, and the slowest call in ms. Usage: cumask_probe.py <kernel> <m> <n> <k>."""
import ctypes
import json
import os
import sys
import time

os.environ["KBCHECK_NO_TRACER"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/exp")
sys.path.insert(0, HERE)
import torch  # noqa: E402

import kbcheck as kb  # noqa: E402

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
TRIES = 20


def masked_stream(n_cus):
    # the HIP runtime torch loaded (another libamdhip64 on the path would make a stream torch cannot use)
    path = next(line.split()[-1] for line in open("/proc/self/maps") if "libamdhip64" in line)
    hip = ctypes.CDLL(path)
    words = (ctypes.c_uint32 * 8)(*[0] * 8)
    for cu in range(n_cus):
        words[cu // 32] |= 1 << (cu % 32)
    handle = ctypes.c_void_p()
    err = hip.hipExtStreamCreateWithCUMask(ctypes.byref(handle), 8, words)
    assert err == 0, err
    return torch.cuda.ExternalStream(handle.value)


def kernel(name, m, n, k):
    if name.startswith("aiter_ft_sk"):
        import arms
        s = int(name[len("aiter_ft_sk"):])
        return arms.hgemm(64, 64, 64, s, 2, 2) if m >= 64 else arms.hgemm(16, 32, 64, s, 1, 2)
    if name.startswith("p1A_m"):  # the lane's own configuration at this m (FOLD 1 MAP 0 at m <= 64, FOLD 2 above)
        mod = kb.load_dir(os.path.join(HERE, "p1A"))
        return mod.run
    raise ValueError(name)


def main():
    name, m, n, k = sys.argv[1], *map(int, sys.argv[2:5])
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
    call = task.kernel_call(task.cases[0])
    ref = (call["a"].float() @ call["b"].float().t())
    torch.cuda.synchronize()
    fn = kernel(name, m, n, k)
    fn(**call)
    torch.cuda.synchronize()
    tol = 8 * ref.abs().max().item() * 2 ** -8  # far above a split-K's reordering, far below a lost partial
    out = {}
    for n_cus in (16, 64, 128, 256):
        stream = masked_stream(n_cus)
        wrong = nan = 0
        slowest = 0.0
        walls = []
        for _ in range(TRIES):
            call["out"].fill_(0)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.cuda.stream(stream):
                fn(**call)
            stream.synchronize()
            walls.append((time.time() - t0) * 1e3)
            slowest = max(slowest, walls[-1])
            o = call["out"].float()
            nan += int(torch.isnan(o).any().item())
            wrong += int(((o - ref).abs().max().item()) > tol)
        out[n_cus] = {"wrong": wrong, "nan": nan, "slowest_ms": slowest, "median_ms": sorted(walls)[len(walls) // 2], "tries": TRIES}
    print("RESULT " + json.dumps(out))


if __name__ == "__main__":
    main()

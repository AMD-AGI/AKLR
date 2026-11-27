"""Runs probe.hip (built here with ROCm clang into a temporary folder) through ctypes HIP module calls.

flat_probe(reps) -> {variant: {"first": [ticks], "again": [ticks], "stale_first": lanes, "stale_again": lanes}}
    One wave per launch, a fresh 4 KiB-apart line per launch in a 256 MiB buffer that a 512 MiB write evicted
    from L2 and MALL first ("first": first read of the line, "again": the same line read right after). Ticks are
    s_memtime deltas from just before the load to just after the wait; "stale" counts lanes whose register still
    held the sentinel right after the wait. The launches of one repeat share a kbcheck quiet block (nothing else on the card).
agpr_lds() -> lanes (of 64) whose value came back right through AGPR -> ds_write_b128 -> LDS -> ds_read_b32 -> AGPR.
"""
import ctypes
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANTS = ("flat_lgkm", "global_lgkm", "flat_vm", "global_vm", "flat_both")
SENTINEL = 0x7EADBEEF


def _module():
    out = Path(tempfile.mkdtemp(prefix="kbprobe_")) / "probe.co"
    subprocess.run(["/opt/rocm/llvm/bin/clang", "-x", "hip", "--offload-arch=gfx950", "--offload-device-only",
                    "--no-gpu-bundle-output", "-O3", "-o", str(out), str(HERE / "probe.hip")], check=True)
    torch.zeros(1, device="cuda")  # context up
    hip = ctypes.CDLL("libamdhip64.so")
    mod = ctypes.c_void_p()
    assert hip.hipModuleLoad(ctypes.byref(mod), str(out).encode()) == 0
    return hip, mod


def _launch(hip, mod, name, *ptrs):
    f = ctypes.c_void_p()
    assert hip.hipModuleGetFunction(ctypes.byref(f), mod, name.encode()) == 0
    args = [ctypes.c_void_p(p) for p in ptrs]
    params = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.pointer(a), ctypes.c_void_p) for a in args])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    assert hip.hipModuleLaunchKernel(f, 1, 1, 1, 64, 1, 1, 0, stream, params, None) == 0


def flat_probe(reps=40):
    kb.take_gpu()
    hip, mod = _module()
    data = torch.arange(64 << 20, dtype=torch.int32, device="cuda")  # 256 MiB
    evict = torch.empty(128 << 20, dtype=torch.int32, device="cuda")  # 512 MiB
    ticks = torch.zeros(2, dtype=torch.int64, device="cuda")
    seen = torch.zeros(128, dtype=torch.int32, device="cuda")
    res = {v: {"first": [], "again": [], "stale_first": 0, "stale_again": 0} for v in VARIANTS}
    line = 0
    for r in range(reps):
        evict.fill_(r)
        torch.cuda.synchronize()
        with kb.quiet():
            got = {}
            for v in VARIANTS:
                line += 1
                _launch(hip, mod, v, data.data_ptr() + line * 4096, ticks.data_ptr(), seen.data_ptr())
                torch.cuda.synchronize()
                got[v] = (line, ticks.clone(), seen.clone())
        for v in VARIANTS:
            line, ticks_v, seen_v = got[v]
            t = ticks_v.tolist()
            s = seen_v.view(2, 64)
            res[v]["first"].append(float(t[0]))
            res[v]["again"].append(float(t[1]))
            res[v]["stale_first"] += int((s[0] == SENTINEL).sum())
            res[v]["stale_again"] += int((s[1] == SENTINEL).sum())
            want = data[line * 1024: line * 1024 + 64]
            assert bool((s[(s == SENTINEL).logical_not()] == want.repeat(2, 1)[(s == SENTINEL).logical_not()]).all())
    return res


def agpr_lds():
    kb.take_gpu()
    hip, mod = _module()
    x = torch.randint(-(1 << 30), 1 << 30, (64,), dtype=torch.int32, device="cuda")
    y = torch.zeros_like(x)
    _launch(hip, mod, "agpr_lds", x.data_ptr(), y.data_ptr())
    torch.cuda.synchronize()
    return int((x == y).sum())


if __name__ == "__main__":
    import statistics
    print("agpr", agpr_lds())
    for v, d in flat_probe(int(sys.argv[1]) if len(sys.argv) > 1 else 10).items():
        print(v, statistics.median(d["first"]), statistics.median(d["again"]), d["stale_first"], d["stale_again"])

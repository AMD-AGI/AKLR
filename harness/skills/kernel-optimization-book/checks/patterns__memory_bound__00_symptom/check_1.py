"""patterns/memory_bound.md, section "Symptom", line 17 (evidence E2):

  "Bytes moved / wall time is near the stream bandwidth measured on the same box with the kernel's own read/write
   ratio (S1, S15); a rate above that ceiling means caches serve part of the traffic and the kernel is not at the
   HBM limit (S2). A copy ceiling does not judge a read-only kernel: on MI355X a cold read-only HIP stream with no
   L2 hits ran 1.13-1.23x a 1:1 copy in steady state (field, E2)."

E2's HIP microbenchmark is not in a repository here; stream.py beside this file rebuilds it: 16 B grid-stride
loads (2048 blocks x 256 threads, 4 loads in flight per thread), a read-only stream and a 1:1 copy, each with
ordinary or non-temporal accesses. Both arms of a place move the same bytes (read-only: 2S bytes read; copy: S read
and S written), so the ratio of times is the ratio of bandwidths. Ruler: AKLR's graph timer, cache flushed before
each call (E2 used rocprofv3/hipEvent with a 2 GiB flush). Axis: bytes moved, 64 MiB (under the 256 MiB MALL)
to 4 GiB.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "patterns__memory_bound__00_symptom", "page": "patterns/memory_bound.md", "statements": [17]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
MIB = 1 << 20
SIZES = [64 * MIB, 512 * MIB, 2048 * MIB, 4096 * MIB]   # total bytes moved per call
BLOCKS = 2048
R, RNT = "read-only stream, 16 B loads", "read-only stream, 16 B non-temporal loads"
C, CNT = "1:1 copy, 16 B loads/stores", "1:1 copy, 16 B non-temporal stores"


def run():
    import torch
    sys.path.insert(0, str(HERE))
    import stream
    mod = stream.build()
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    sink = torch.zeros(4, dtype=torch.int32, device="cuda")
    points, rates = [], {}
    for total in SIZES:
        src = torch.randint(-2**31, 2**31 - 1, (total // 4,), dtype=torch.int32, device="cuda")
        half = src[: total // 8]
        dst = torch.empty_like(half)
        mod.copy_stream(half, dst, 0, BLOCKS); torch.cuda.synchronize()
        assert torch.equal(half, dst)
        mod.copy_stream(half, dst, 1, BLOCKS); torch.cuda.synchronize()
        assert torch.equal(half, dst)
        arms = {R: lambda: mod.read_stream(src, sink, 0, BLOCKS),
                RNT: lambda: mod.read_stream(src, sink, 1, BLOCKS),
                C: lambda: mod.copy_stream(half, dst, 0, BLOCKS),
                CNT: lambda: mod.copy_stream(half, dst, 1, BLOCKS),
                R + " (control copy)": lambda: mod.read_stream(src, sink, 0, BLOCKS)}
        t = kb.time_arms(task, arms, rounds=16)
        assert int(sink[0]) == 0
        place = {"op": "stream", "bytes_moved_mib": total // MIB}
        best_copy = CNT if sorted(t[CNT])[8] < sorted(t[C])[8] else C
        points.append(kb.point(place, t[R], t[C], labels=(R, C), claim="a", line=17, original=total >= 2048 * MIB))
        points.append(kb.point(place, t[R], t[CNT], labels=(R, CNT), claim="a", line=17))
        points.append(kb.point(place, t[RNT], t[R], labels=(RNT, R), line=17))
        points.append(kb.point(place, t[R], t[R + " (control copy)"], labels=(R, R + " (control copy)"),
                               control=True, line=17))
        for name in (R, RNT, C, CNT):
            tbs = [total / (us * 1e-6) / 1e12 for us in t[name]]
            rates[(total, name)] = sorted(t[name])[8]
            points.append(kb.value(place, tbs, what=f"bandwidth TB/s, {name}", unit="TB/s", line=17))
        del src, dst, half
        torch.cuda.empty_cache()
    # E2's steady-state number: slope of time over bytes, here between 2 and 4 GiB moved
    slope = {name: (4096 - 2048) * MIB / ((rates[(4096 * MIB, name)] - rates[(2048 * MIB, name)]) * 1e-6) / 1e12
             for name in (R, RNT, C, CNT)}
    return {"points": points, "finding": "steady-state TB/s (slope 2->4 GiB moved, median times): "
            + ", ".join(f"{k}: {v:.2f}" for k, v in slope.items())
            + f"; read-only over best copy {slope[R] / max(slope[C], slope[CNT]):.3f}x"}

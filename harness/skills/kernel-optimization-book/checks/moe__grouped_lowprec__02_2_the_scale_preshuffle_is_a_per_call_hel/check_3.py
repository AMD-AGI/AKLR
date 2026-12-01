"""moe/grouped_lowprec.md section 2 "The scale preshuffle is a per-call helper kernel", line 74 (evidence E5, E6, E36).

  74: "Price it in the stream, over many rounds. (E5, E36) Turning the MXFP8 repack off read 6 us slower in one A/B and
       about 17 us faster over 31 interleaved rounds, both inside the noise: do not count on the repack warming L2 for
       the GEMM. (E6) A trace overstated such kernels 2-3x against their in-stream cost."

Turbo's MXFP8/MXFP4 grouped GEMMs (E5, E36, E6) are not on this machine, so the repack-off A/B is not measured here.
E6's relation (kernel-trace time of a small helper kernel against its in-stream cost) is measured on repack.hip (the
LDS-staged E8M0 repack of check_2) behind a GEMM (aiter's bf16 GEMM, the baseline of AKLR's gemm task, m=1024,
n=1024, k=7168):
  trace ruler    = kbcheck's own reading of the repack alone (sum of the kernel's traced durations in a CUDA graph,
                   cache flushed before each call: rocprofiler-sdk kernel records, the ruler E6 calls "trace");
  in-stream ruler = built here as E6 built it: a CUDA graph of REPS x [L2 flush, GEMM, n repack launches] for
                   n = 0, 1, 2, 4, replayed and timed by events around the replay (wall time on the stream), inside
                   kbcheck's card() and one quiet() block per round (nothing else on the GPU), rounds in shuffled
                   order of n; the slope over n (least squares) is the in-stream cost of one repack launch. Launches
                   after the first of a call find the scales in L2 (as E6's duplicated launch did).
Places: repack M x K/32 = 16384 x 96 (4.8 us), 131072 x 96 (7 us, the E2/E3 workload's A side), 524288 x 192 (34 us).
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "moe__grouped_lowprec__02_2_the_scale_preshuffle_is_a_per_call_hel", "page": "moe/grouped_lowprec.md",
        "statements": [74]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
PLACES = [(16384, 96), (131072, 96), (524288, 192)]
NS = [0, 1, 2, 4]
REPS = 100
ROUNDS = 16


def slope(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def run():
    from aklr.core.utils.testing import flush_l2_cache

    torch.manual_seed(0)
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1024}]))
    case = task.cases[0]
    call = task.api_call(case)
    gemm = lambda: task.contract.baseline.baseline(**call)
    launches, keep = {}, []
    for m, ksb in PLACES:
        kd = ksb // 4
        src = torch.randint(-2**31, 2**31 - 1, (m, kd), dtype=torch.int32, device="cuda")
        dst = torch.empty_like(src)
        keep += [src, dst]
        mod = Module(HERE / "repack.hip", (f"KSB={ksb}", "SLABS=1", "BLK=256", "READ4=0"))
        launch = mod.launcher("repack", m // 64, 256, src, dst)
        keep.append(mod)
        launch()
        torch.cuda.synchronize()
        if not torch.equal(dst.view(-1), src.view(m // 64, 64, kd).transpose(1, 2).contiguous().view(-1)):
            raise RuntimeError(f"M={m}: wrong output")
        launches[(m, ksb)] = launch
    # trace ruler: kbcheck's reading of each repack alone, and of the GEMM alone
    arms = {f"repack M{m} ks{ksb}": fn for (m, ksb), fn in launches.items()}
    arms["gemm"] = gemm
    arms["repack M131072 ks96 (again)"] = launches[(131072, 96)]
    trace = kb.time_arms(task, arms, rounds=ROUNDS)
    # in-stream ruler
    stream = torch.cuda.Stream()
    graphs = {}
    with kb.card():
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            gemm()
            for key, launch in launches.items():
                for n in NS:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g, stream=stream):
                        for _ in range(REPS):
                            flush_l2_cache()
                            gemm()
                            for _ in range(n):
                                launch()
                    graphs[(key, n)] = g
            torch.cuda.synchronize()
            for g in graphs.values():
                g.replay()
            torch.cuda.synchronize()
            wall = {k: [] for k in graphs}
            for r in range(-1, ROUNDS):
                order = random.Random(f"instream:{r}").sample(list(graphs), k=len(graphs))
                with kb.quiet():
                    for k in order:
                        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        s.record(stream)
                        graphs[k].replay()
                        e.record(stream)
                        e.synchronize()
                        if r >= 0:
                            wall[k].append(s.elapsed_time(e) * 1000.0 / REPS)
    points = []
    for (m, ksb) in PLACES:
        place = {"op": "e8m0_scale_repack_probe", "m": m, "k": ksb * 32, "after": "bf16 gemm m1024 n1024 k7168"}
        slopes = [slope(NS, [wall[((m, ksb), n)][r] for n in NS]) for r in range(ROUNDS)]
        tr = trace[f"repack M{m} ks{ksb}"]
        tmed = sorted(tr)[len(tr) // 2]
        points.append(kb.value(dict(place, ruler="in-stream slope"), slopes,
                               what="in-stream us per repack launch (event wall-time slope over 0/1/2/4 launches)",
                               line=74))
        points.append(kb.value(dict(place, ruler="kernel trace"), tr, what="kbcheck kernel-trace us of the repack alone",
                               line=74))
        points.append(kb.value(dict(place, ruler="trace over in-stream"), [tmed / s for s in slopes],
                               what="kernel-trace time over in-stream cost (E6: 2-3x)", claimed=2.5, unit="x",
                               original=(m == 131072), line=74))
    g0 = [wall[(PLACES[1], 0)][r] for r in range(ROUNDS)]
    points.append(kb.value({"op": "gemm", "m": 1024, "n": 1024, "k": 7168, "ruler": "in-stream, flush + gemm"}, g0,
                           what="event wall us per [flush, gemm] in the graph", line=74))
    points.append(kb.point({"op": "e8m0_scale_repack_probe", "m": 131072, "k": 3072, "ruler": "kernel trace"},
                           trace["repack M131072 ks96"], trace["repack M131072 ks96 (again)"],
                           labels=("repack 1 slab/WG", "repack 1 slab/WG again"), control=True, line=74))
    for (m, ksb) in PLACES:
        first = [wall[((m, ksb), 1)][r] - wall[((m, ksb), 0)][r] for r in range(ROUNDS)]
        points.append(kb.value({"op": "e8m0_scale_repack_probe", "m": m, "k": ksb * 32,
                                "after": "bf16 gemm m1024 n1024 k7168", "ruler": "in-stream, first launch"}, first,
                               what="in-stream us of the first (L2-cold) repack launch after the GEMM (n=1 minus n=0)",
                               line=74))
    med = {f"{k[0]} n{k[1]}": sorted(v)[len(v) // 2] for k, v in wall.items()}
    return {"points": points, "finding": "in-stream wall us per call: " + ", ".join(f"{k}={v:.2f}" for k, v in med.items())
            + "; trace us: " + ", ".join(f"{k}={sorted(v)[len(v)//2]:.2f}" for k, v in trace.items())}

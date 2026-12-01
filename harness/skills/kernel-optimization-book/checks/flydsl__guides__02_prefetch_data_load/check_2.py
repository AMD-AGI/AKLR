"""flydsl/guides.md, section prefetch-data-load, the timing side.

  line 90: "a loop of loads with no compute can still gain from prefetch when few waves are resident, so decide by
            occupancy" (unmarked; its pointer is a HIP measurement in kernels/flydsl_authoring_method.md)
  line 82 (E3), its consequence: "a vmcnt(0) before the back edge ... still ends the overlap at the iteration
            boundary"

A streaming reduction over 256 MiB of fp32 (x read once, from HBM: the ruler flushes the cache) in FlyDSL: every
lane sums one dwordx4 per round over n rounds, one runtime `range(..., init=)` loop. Arms (loops.py):
  plain     load then add each round
  prefetch  the next round's load issued before this round's add, carried through init=/yield (one round deep)
each with LLVM unrolling off (`unroll=1`, E3's setting) and at FlyDSL's default (no annotation: LLVM unrolls the
runtime loop); and the same three loops on fx.ptr_load (global_load_dwordx4) with unrolling off: plain,
prefetch 1 round ahead, prefetch 2 rounds ahead. Resident waves are set by the grid: 256 blocks x 64 threads (1 wave per CU, 0.25 per SIMD) up to
4096 blocks x 256 threads. Total bytes are the same at every place, so times compare across places too.
"""
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
META = {"order": "flydsl__guides__02_prefetch_data_load", "page": "flydsl/guides.md", "statements": [90, 82]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
ELEMS = 64 * 1024 * 1024  # 256 MiB of fp32
VEC = 4
# (blocks, threads): waves per CU = blocks * threads / 64 / 256 when every CU gets the same share
PLACES = [(256, 64), (256, 256), (1024, 256), (4096, 256)]


def run():
    import torch
    import loops

    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    x = torch.randn(ELEMS, dtype=torch.float32, device="cuda")
    points = []
    for blocks, threads in PLACES:
        n = ELEMS // (blocks * threads * VEC)
        o = torch.zeros(blocks * threads * VEC, dtype=torch.float32, device="cuda")
        want = x.view(blocks, n, threads * VEC).sum(1).reshape(-1)
        arms = {}
        for kind in ("plain", "prefetch"):
            for unroll, tag in ((1, "u1"), (None, "udef")):
                launch = loops.launcher(loops.make(kind, unroll=unroll, stride=threads * VEC, vec=VEC), blocks, threads)
                fn = (lambda launch=launch, n=n, o=o: launch(x, o, n, torch.cuda.current_stream()))
                o.zero_(); fn(); torch.cuda.synchronize()
                err = float((o - want).abs().max() / want.abs().max())
                print(blocks, threads, kind, tag, "max rel err", err, flush=True)
                assert err < 1e-5, (kind, tag, err)
                arms[f"{kind}_{tag}"] = fn
        for kind in ("plain", "bare", "bare2"):
            launch = loops.launcher_ptr(loops.make_ptr(kind, unroll=1, stride=threads * VEC, vec=VEC), blocks, threads)
            fn = (lambda launch=launch, n=n, o=o: launch(x.data_ptr(), o, n, torch.cuda.current_stream()))
            o.zero_(); fn(); torch.cuda.synchronize()
            err = float((o - want).abs().max() / want.abs().max())
            print(blocks, threads, "ptr", kind, "max rel err", err, flush=True)
            assert err < 1e-5, ("ptr", kind, err)
            arms[f"ptr_{kind}"] = fn
        arms["plain_u1_again"] = arms["plain_u1"]
        t = kb.time_arms(task, arms, rounds=16)
        waves_cu = blocks * threads / 64 / 256
        place = {"op": "flydsl_stream_reduce", "bytes": ELEMS * 4, "blocks": blocks, "threads": threads,
                 "waves_per_cu": waves_cu, "rounds_per_lane": n}
        for k, v in t.items():
            print(place, k, sorted(v)[len(v) // 2], flush=True)
        points.append(kb.point(place, t["plain_u1"], t["plain_u1_again"], labels=(
            "load-then-add loop, no unroll", "load-then-add loop, no unroll (again)"), control=True, line=90))
        low = waves_cu <= 1
        points.append(kb.point(dict(place, unroll="off"), t["prefetch_u1"], t["plain_u1"], labels=(
            "register prefetch 1 round ahead, no unroll", "load-then-add loop, no unroll"),
            claim="a" if low else None, original=False, line=90))
        points.append(kb.point(dict(place, unroll="llvm default"), t["prefetch_udef"], t["plain_udef"], labels=(
            "register prefetch 1 round ahead, LLVM-unrolled", "load-then-add loop, LLVM-unrolled"),
            claim="a" if low else None, original=False, line=90))
        points.append(kb.point(dict(place, unroll="off", load="global_load (fx.ptr_load)"), t["ptr_bare"],
            t["ptr_plain"], labels=("global_load prefetch 1 round ahead, no unroll", "global_load load-then-add, no unroll"),
            claim="a" if low else None, original=False, line=90))
        points.append(kb.point(dict(place, unroll="off", load="global_load (fx.ptr_load)", depth=2), t["ptr_bare2"],
            t["ptr_plain"], labels=("global_load prefetch 2 rounds ahead, no unroll", "global_load load-then-add, no unroll"),
            claim="a" if low else None, original=False, line=90))
        points.append(kb.point(dict(place, arm="load-then-add"), t["plain_udef"], t["plain_u1"], labels=(
            "load-then-add loop, LLVM-unrolled", "load-then-add loop, no unroll"), claim=None, line=82))
    return {"points": points, "finding": "prefetch vs plain streaming-reduce loop across resident waves"}

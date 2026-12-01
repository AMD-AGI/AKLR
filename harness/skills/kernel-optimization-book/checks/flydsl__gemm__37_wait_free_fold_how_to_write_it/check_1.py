"""flydsl/gemm.md line 438 (section "wait_free_fold How to write it", evidence E10):

"The id was the same in every workgroup of a launch and grew from launch to launch, eager and in graph replays; a
second stream started again at 0 with a different queue address, so put queue bits in the tag. The launch-tagged
counter's swap is `llvm.cmpxchg(ptr, expected, new, monotonic, monotonic, syncscope="agent", alignment=8)` on an
`!llvm.ptr<1>`; `llvm.ExtractValueOp(T.i64, res, [0])` is the word it found and `[1]` an `i1`, whether it swapped.
A raw buffer store of a partial with `sc0 sc1` takes `aux=ir.IntegerAttr.get(T.i32, 17)`: FlyDSL wraps the load
(`rocdl.raw_ptr_buffer_load` turns an int `aux` into the attribute) but not the store, whose generated builder
raises on a Python int."

probe/probe.py is a FlyDSL kernel whose workgroups each store the dispatch id and queue pointer they read and the
two results of two llvm.cmpxchg calls written exactly as the statement gives them. Readings are values (ids,
counts, 0/1 outcomes), not times; one timing control (the delivered N=1536 K=7168 fold kernel against itself)
gives the ruler's floor as every check must.
"""
import os
import subprocess
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "probe"))

META = {"order": "flydsl__gemm__37_wait_free_fold_how_to_write_it", "page": "flydsl/gemm.md", "statements": [438]}
LINE = 438
DELIVERED = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1536_k7168/748c8196724951da.json"


def _v(place, values, what, claimed=None, unit="count"):
    return kb.value({"op": "probe_dispatch_id", **place}, [float(x) for x in values], what=what, claimed=claimed,
                    unit=unit, line=LINE)


def run():
    import torch
    import probe as p

    points, notes = [], []
    REC = p.REC
    seen = []  # (queue ptr, id) of every launch

    # 1. one id per launch, at grids below, at and above one round of 256 CUs; eager launches back to back
    for grid in (64, 512, 4096):
        p.build(grid)
        bufs = [(torch.zeros(grid * REC, dtype=torch.int64, device="cuda"),
                 torch.full((grid,), 7, dtype=torch.int64, device="cuda")) for _ in range(4)]
        torch.cuda.synchronize()
        s = torch.cuda.current_stream()
        for O, W in bufs:
            p.build(grid)(O, W, stream=p.fx.Stream(s))
        torch.cuda.synchronize()
        recs = [O.view(grid, REC).cpu() for O, _ in bufs]
        distinct = [len(r[:, 0].unique()) for r in recs]
        ids = [int(r[0, 0]) for r in recs]
        steps = [b - a for a, b in zip(ids, ids[1:])]
        seen += [(int(r[0, 1]), int(r[0, 0])) for r in recs]
        notes.append(f"eager grid {grid}: ids {ids}")
        points.append(_v({"mode": "eager", "grid": grid}, distinct, "distinct dispatch ids among a launch's workgroups",
                         claimed=1))
        points.append(_v({"mode": "eager_step", "grid": grid}, steps,
                         "id step between back-to-back eager launches (no other kernel between)"))
        # cmpxchg as the statement writes it: W=7, swap(7 -> id) then swap(7 -> 99)
        r = recs[0]
        ok1 = int(((r[:, 2] == 7) & (r[:, 3] == 1)).all())
        ok2 = int(((r[:, 4] == r[:, 0]) & (r[:, 5] == 0) & (r[:, 6] == r[:, 0])).all())
        points.append(_v({"mode": "cmpxchg", "grid": grid}, [ok1],
                         "all workgroups: [0] = expected word found, [1] = 1 when it matched", claimed=1))
        points.append(_v({"mode": "cmpxchg_fail", "grid": grid}, [ok2],
                         "all workgroups: [0] = the current word, [1] = 0 when it did not match", claimed=1))
        points.append(_v({"mode": "high_word", "grid": grid}, [max(int(r[0, 0]) >> 32 for r in recs)],
                         "high 32 bits of the id"))

    # eager with the allocation kernels between (as E10's probes: 2, 5, 8)
    ids = []
    for _ in range(3):
        O, W = p.call(512)
        torch.cuda.synchronize()
        ids.append(int(O[0]))
    notes.append(f"eager with zeros+full between: ids {ids}")
    points.append(_v({"mode": "eager_step_with_allocs", "grid": 512}, [b - a for a, b in zip(ids, ids[1:])],
                     "id step between launches with two fill kernels between"))

    # 2. graph replays
    grid = 512
    O = torch.zeros(grid * REC, dtype=torch.int64, device="cuda")
    W = torch.full((grid,), 7, dtype=torch.int64, device="cuda")
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        p.build(grid)(O, W, stream=p.fx.Stream(side))  # warm on the side stream
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        p.build(grid)(O, W, stream=p.fx.Stream(torch.cuda.current_stream()))
    rids, rdist, rq = [], [], []
    for _ in range(4):
        g.replay()
        torch.cuda.synchronize()
        r = O.view(grid, REC).cpu()
        rids.append(int(r[0, 0]))
        rdist.append(len(r[:, 0].unique()))
        rq.append(int(r[0, 1]))
    seen += list(zip(rq, rids))
    notes.append(f"graph replays: ids {rids}, queue {sorted(set(hex(q) for q in rq))}")
    points.append(_v({"mode": "graph", "grid": grid}, rdist, "distinct dispatch ids among a replay's workgroups",
                     claimed=1))
    points.append(_v({"mode": "graph_step", "grid": grid}, [b - a for a, b in zip(rids, rids[1:])],
                     "id step between back-to-back graph replays"))

    # 3. other streams: first id and queue address of each of 8 fresh streams (HIP may map streams onto shared queues)
    main_q = seen[0][0]
    firsts, queues = [], []
    streams = [torch.cuda.Stream() for _ in range(8)]
    for st in streams:
        O, W = (torch.zeros(64 * REC, dtype=torch.int64, device="cuda"),
                torch.full((64,), 7, dtype=torch.int64, device="cuda"))
        torch.cuda.synchronize()
        p.build(64)(O, W, stream=p.fx.Stream(st))
        torch.cuda.synchronize()
        r = O.view(64, REC).cpu()
        firsts.append(int(r[0, 0]))
        queues.append(int(r[0, 1]))
        seen.append((int(r[0, 1]), int(r[0, 0])))
    notes.append(f"8 new streams: first ids {firsts}; queues {[hex(q) for q in queues]}; main queue {hex(main_q)}")
    points.append(_v({"mode": "second_stream_first_id", "streams": 1}, [firsts[0]],
                     "dispatch id of the first launch on a new stream"))
    points.append(_v({"mode": "new_streams_distinct_queues", "streams": 8}, [len(set(queues) | {main_q})],
                     "distinct queue addresses among the main stream and 8 new streams"))
    points.append(_v({"mode": "streams_id_collisions", "streams": 8}, [len(firsts) + 1 - len(set(firsts) | {seen[0][1]})],
                     "launches on distinct streams that read an id another stream's launch also read"))
    points.append(_v({"mode": "queue_id_pair_collisions", "launches": len(seen)}, [len(seen) - len(set(seen))],
                     "(queue, id) pairs read twice among all launches", claimed=None))

    # 4. the buffer store's aux: a Python int raises, the attribute builds and gives sc0 sc1; the load wrapper takes an int
    from flydsl._mlir import ir
    from flydsl.expr.typing import T
    e_int = p.store_aux_builds(17)
    e_attr = p.store_aux_builds(lambda: ir.IntegerAttr.get(T.i32, 17))
    e_load = p.load_aux_builds(17)
    notes.append(f"store aux=17 int: {e_int}; store IntegerAttr: {e_attr}; load wrapper int: {e_load}")
    points.append(_v({"mode": "store_aux_int_raises"}, [int(e_int is not None)],
                     "RawPtrBufferStoreOp(aux=17 as a Python int) raises", claimed=1))
    points.append(_v({"mode": "store_aux_attr_builds"}, [int(e_attr is None)],
                     "RawPtrBufferStoreOp(aux=ir.IntegerAttr.get(T.i32, 17)) builds and stores", claimed=1))
    points.append(_v({"mode": "load_wrapper_aux_int"}, [int(e_load is None)],
                     "rocdl.raw_ptr_buffer_load(aux=17 as a Python int) builds and loads", claimed=1))
    isa = {}
    for aux in (17, 0):
        out = subprocess.run([sys.executable, os.path.join(HERE, "probe", "isa_aux.py"), str(aux)],
                             capture_output=True, text=True, timeout=300,
                             env={**os.environ, "KBCHECK_NO_TRACER": "1"}).stdout
        isa[aux] = [ln[4:] for ln in out.splitlines() if ln.startswith("ISA ")]
    notes.append(f"ISA store aux=17: {isa[17]}; aux=0: {isa[0]}")
    points.append(_v({"mode": "isa_store_aux17_sc0sc1"}, [int(bool(isa[17]) and all("sc0 sc1" in s for s in isa[17]))],
                     "aux=17 store assembles to buffer_store ... sc0 sc1", claimed=1))
    points.append(_v({"mode": "isa_store_aux0_plain"}, [int(bool(isa[0]) and not any("sc0" in s or "sc1" in s for s in isa[0]))],
                     "aux=0 store carries no sc bits", claimed=1))

    # 5. control: the delivered launch-tagged fold kernel against itself
    task = kb.Task(kb.schema_text(DELIVERED, axes={"n": 1536, "k": 7168}, workloads=[{"m": 80}]))
    ker = kb.load_impl(DELIVERED)
    case = task.cases[0]
    acc = kb.accuracy(task, ker.run, case)
    notes.append(f"delivered n1536 k7168 {case} accuracy {acc}")
    t = kb.time_kernels(task, case, {"fold_a": ker.run, "fold_b": ker.run})
    m = int(kb._case_axes(case)["m"])
    points.append(kb.point({"op": "gemm", "n": 1536, "k": 7168, "m": m}, t["fold_a"], t["fold_b"],
                           labels=("launch-tagged split-K fold", "launch-tagged split-K fold (same)"),
                           control=True, line=LINE))
    return {"points": points, "notes": notes,
            "finding": "; ".join(notes)}

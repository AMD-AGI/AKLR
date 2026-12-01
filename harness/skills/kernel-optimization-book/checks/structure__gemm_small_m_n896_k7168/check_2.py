"""Structure at m 8-256 on a bf16 GEMM N 896 x K 7168, order structure__gemm_small_m_n896_k7168, statements 2 and 4:

2: "At m >= 8 p1A's structure is faster than p1B's (4.61 against 4.99 us at m 16, 2.5% at m 64, 2.3% at m 256). The
two differ in: the splits of a tile placed on one XCD with the partial sums left in L2 (m <= 64) against device
scope with every split reading its partners; an arrival counter with one folding split (m >= 128); 64x64 tiles
against 32x56 and 64x56; a 64-bit against a 32-bit launch tag. Which difference carries the gain at which m."
4: "Both kernels read 7.0-11.9 us at m 64-256 against a byte bound of 2.1-2.6 us: what the time above the bound is."

Arms: copies of the lanes' kernels beside this file, and one-knob changes of their configuration tables:
  p1A (split-K across workgroups, tiles 16x16..64x64, fold in launch), p1B (split-K across workgroups, 32x32..64x56)
  p1A with its splits spread over the XCDs at device scope (MAP 1) instead of one XCD with slots in L2 (MAP 0):
      m 16, 64 (FOLD 0: the tag-polling fold that MAP 1 allows), m 256 (same arrival counter, FOLD 2, both maps)
  p1B with a 64x64 tile instead of 32x56 (m 128) / 64x56 (m 256)
  a read of B alone (torch.sum of B in fp32): the floor of reading B's 12.8 MB on this ruler
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "structure__gemm_small_m_n896_k7168", "page": "gemm/small_m.md", "statements": [2, 4]}
HERE = Path(__file__).resolve().parent
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
N, K = 896, 7168
MS = (8, 16, 32, 64, 128, 256)


def p1a_variant(changes):
    mod = kb.load_dir(HERE / "p1A")
    for m, cfg in changes.items():
        mod._SR_CONFIG[m] = cfg
    mod._launcher.cache_clear()
    return mod


def p1b_variant(changes):
    mod = kb.load_dir(HERE / "p1B")
    for m, cfg in changes.items():
        mod._CONFIGS[m] = cfg
    mod._compiled.cache_clear()
    return mod


A_LABEL = {8: "p1A: 16x16 tile, split 4, splits on one XCD, slots in L2, tag-seeing fold",
           16: "p1A: 16x32 tile, split 8, splits on one XCD, slots in L2, tag-seeing fold",
           32: "p1A: 32x32 tile, split 8, splits on one XCD, slots in L2, tag-seeing fold",
           64: "p1A: 64x32 tile, split 8, splits on one XCD, slots in L2, tag-seeing fold",
           128: "p1A: 64x64 tile, split 8, splits over XCDs, arrival counter, one folder",
           256: "p1A: 64x64 tile, split 4, splits over XCDs, arrival counter, one folder"}
B_LABEL = {8: "p1B: 32x32 tile, split 8, device scope, every split reads partners",
           16: "p1B: 32x32 tile, split 8, device scope, every split reads partners, 1 helper wave",
           32: "p1B: 32x32 tile, split 8, device scope, every split reads partners, 2 helper waves",
           64: "p1B: 32x32 tile, split 4, device scope, every split reads partners, 2 helper waves",
           128: "p1B: 32x56 tile, split 4, device scope, every split reads partners, 3 helper waves",
           256: "p1B: 64x56 tile, split 4, device scope, every split reads partners"}


def run():
    p1a = kb.load_dir(HERE / "p1A")
    p1b = kb.load_dir(HERE / "p1B")
    # one knob each (the delivered row of the table, then the change)
    a_map1 = p1a_variant({16: (16, 32, 8, 8, 1, 2, 1, 2, 4, 0, 1), 64: (64, 32, 8, 8, 4, 2, 1, 2, 4, 0, 1)})
    a_map0 = p1a_variant({256: (64, 64, 4, 7, 4, 2, 1, 2, 4, 2, 0)})
    b_64 = p1b_variant({128: (64, 64, 64, 2, 4, 4, False, True, False, 0),
                        256: (64, 64, 64, 2, 4, 4, False, True, False, 0)})
    extra = {16: {"p1A splits over XCDs, device scope, tag-polling fold (MAP 1, FOLD 0)": a_map1},
             64: {"p1A splits over XCDs, device scope, tag-polling fold (MAP 1, FOLD 0)": a_map1},
             128: {"p1B with a 64x64 tile": b_64},
             256: {"p1A arrival counter with its splits on one XCD, slots in L2 (MAP 0)": a_map0,
                   "p1B with a 64x64 tile": b_64}}
    task = kb.Task(kb.schema_text(GEMM, axes={"n": N, "k": K}, workloads=[{"m": m} for m in MS]))
    points, notes = [], []
    for case in task.cases:
        m = int(case.split("=")[1])
        place = {"op": "gemm", "n": N, "k": K, "m": m}
        arms = {"p1A": p1a.run, "p1B": p1b.run, **{name: mod.run for name, mod in extra.get(m, {}).items()}}
        mods = {"p1A": p1a, "p1B": p1b, **extra.get(m, {})}
        try:
            for name, mod in mods.items():
                acc = kb.accuracy(task, mod.run, case)["out"]
                notes.append(f"m={m} {name} snr {acc['snr_db']:.1f} dB")
                assert acc["snr_db"] > 40, (m, name, acc)
            call = task.kernel_call(case)
            fns = {name: (lambda run=run: run(**call)) for name, run in arms.items()}
            if m == 64:
                fns["p1A_again"] = lambda: p1a.run(**call)
            if m in (1, 64, 256):
                b = call["b"]
                fns["read B"] = lambda: b.sum(dtype=__import__("torch").float32)
            t = kb.time_arms(task, fns)
        except Exception as error:  # noqa: BLE001
            notes.append(f"m={m} failed: {type(error).__name__}: {error}")
            continue
        points.append(kb.point(place, t["p1A"], t["p1B"], labels=(A_LABEL[m], B_LABEL[m]), claim="a",
                               original=True, line=2))
        if m == 64:
            points.append(kb.point(place, t["p1A"], t["p1A_again"], labels=(A_LABEL[m], A_LABEL[m] + " (again)"),
                                   control=True, line=2))
        for name in extra.get(m, {}):
            if name.startswith("p1A"):
                points.append(kb.point(place, t["p1A"], t[name], labels=(A_LABEL[m], name), line=2))
            else:
                points.append(kb.point(place, t["p1B"], t[name], labels=(B_LABEL[m], name), line=2))
        fastest = min(("p1A", "p1B"), key=lambda x: sorted(t[x])[len(t[x]) // 2])
        bound = (N * K + m * K + m * N) * 2 / 6.5e6   # us at 6.5 TB/s: the bound the statement gives (2.1-2.6 us)
        points.append(kb.value(place, t[fastest], what=f"faster of p1A/p1B ({fastest}) time", line=4,
                               claimed=round(bound, 2), tolerance_pct=10.0))
        if "read B" in t:
            points.append(kb.value(place, t["read B"], what="read of B alone (torch.sum, fp32 accumulate)", line=4))
    return {"points": points, "notes": notes,
            "finding": "p1A against p1B at m 8-256, with one-knob changes for XCD placement and tile"}

"""moe/grouped_tile_pricing.md lines 133, 140, 142 (E20-E24, E38): deleting the dead half's g2s (global-to-LDS
DMAs) as well, with the wait counts lowered by the number deleted.

133: "Deleting the dead half's g2s: lowering vmcnt by the number deleted, when those loads are the youngest in
     flight, is not safe by itself; prove the count by repetition ... (E38) The g2s deletion was about a quarter
     of such a gain, and vmcnt(WLV - n_deleted) raced at all four shapes tried"
142: "Prove any changed count by repetition at small K and wide N"

Turbo's MXFP4/MXFP8/fp8 kernels are not on this machine. Measured here on halfn_g2s/kernel.py (p3A's builder with
the HALF knob of check_1): HALF=1 deletes the dead columns' ds_reads and MFMAs only; HALF=2 also drops B's DMAs
whose rows all lie past n (in the variant body only; the prologue's stages, issued before the branch, keep them)
and lowers each wait of a block refilled in the loop by their count: the deleted DMAs are the youngest of their
block (A is issued first), so the lowered count is exact by construction. Two things are read:
  - repetition: 300 calls of each body at K = 256 (4 K steps, the fewest the builder takes) and at the timed
    shapes, each output compared bit for bit with the first call's and with the full body's;
  - a negative control, HALF=3: the same DMAs deleted and the waits left at the full body's counts, which lets
    each wait pass one load early; it shows whether 300 repeats can see a race at all;
  - time: HALF=2 against HALF=1 at the deep places where check_1 found the MFMA deletion paying.
"""
import sys; sys.path.insert(0, "/exp")
import functools
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_tile_pricing__04_4_boundary_half_tiles_what_to_delete_wha",
        "page": "moe/grouped_tile_pricing.md", "statements": [133, 142]}

GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
HERE = Path(__file__).resolve().parent
BM = {"cols": 128, "cols256": 256, "waves": 128}
BN = {"cols": 96, "cols256": 96, "waves": 192}
REPEAT = [("cols", 336, 256, 8192), ("cols", 1488, 256, 2048), ("waves", 480, 256, 8192)]
TIMED = [("cols", 144, 1024, 65536), ("cols256", 144, 4096, 131072), ("waves", 480, 1024, 32768)]


def _repeat(task, case, fns, calls=300):
    import torch
    with kb.card():
        call = task.kernel_call(case)
        out = {}
        for name, fn in fns.items():
            fn(**call)
            torch.cuda.synchronize()
            first = call["out"].clone()
            bad = 0
            for _ in range(calls):
                call["out"].fill_(0)
                fn(**call)
                torch.cuda.synchronize()
                bad += int(not torch.equal(call["out"], first))
            out[name] = (bad, first)
    return out


def run():
    points, notes = [], []
    g2s = kb.load_dir(HERE / "halfn_g2s")
    for layout, n, k, m in REPEAT + TIMED:
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        fns = {h: functools.partial(g2s.run, layout=layout, half=h) for h in (0, 1, 2, 3)}
        if (layout, n, k, m) not in REPEAT:
            del fns[3]
        rep = _repeat(task, case, fns, calls=300 if (layout, n, k, m) in REPEAT else 50)
        nb = -(-n // BN[layout])
        place = {"op": "gemm", "n": n, "k": k, "m": m, "layout": layout,
                 "rounds": round(-(-m // BM[layout]) * nb / 256, 3)}
        names = ((1, "half-N body, g2s kept"), (2, "half-N body, dead g2s deleted, waits lowered"),
                 (3, "negative control: dead g2s deleted, waits not lowered (under-drained by one load)"))
        for h, name in names:
            if h not in fns:
                continue
            same = bool(__import__("torch").equal(rep[h][1], rep[0][1]))
            notes.append(f"{layout} n={n} k={k} m={m} {name}: {rep[h][0]} of the repeat calls differ from the "
                         f"first; first call {'equal to' if same else 'DIFFERENT from'} the full body's")
            points.append(kb.value({**place, "arm": name}, [float(rep[h][0] + (0 if same else 1))],
                                   what="calls whose output differs from the first call's or the full body's",
                                   unit="count", line=142 if h == 1 else 133))
        if (layout, n, k, m) in TIMED:
            acc = kb.accuracy(task, fns[2], case)
            notes.append(f"{layout} n={n} k={k} m={m} g2s deleted: {acc}")
            arms = {"half-N body, g2s kept": fns[1], "half-N body, dead g2s deleted": fns[2]}
            if layout == "cols":
                arms["half-N body, g2s kept (control)"] = fns[1]
            t = kb.time_kernels(task, case, arms)
            if layout == "cols":
                points.append(kb.point(place, t["half-N body, g2s kept"], t["half-N body, g2s kept (control)"],
                                       labels=("half-N body, g2s kept", "half-N body, g2s kept (control)"),
                                       control=True, line=133))
            points.append(kb.point(place, t["half-N body, dead g2s deleted"], t["half-N body, g2s kept"],
                                   labels=("half-N body, dead g2s deleted", "half-N body, g2s kept"),
                                   claim=None, line=133))
    return {"points": points, "notes": notes,
            "finding": "see notes: repeat counts of the lowered-count body and its time against the g2s-kept body"}

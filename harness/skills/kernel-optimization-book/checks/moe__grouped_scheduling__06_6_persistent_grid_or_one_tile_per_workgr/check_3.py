"""moe/grouped_scheduling.md §6 "Persistent grid or one tile per workgroup", the dense persistent statements
(line 228 decided here; line 236 is decided by check_4 on a FlyDSL kernel, this file only gives context):

line 236 (E36): "Another persistent form worth racing: a dense persistent grid with no workgroup barrier between
  tiles (C staged per wave, the next tile's stages filled by the last K-blocks) beat one tile per workgroup by 3-5%"
  (E36: bf16 dense GEMM N=3072, K=512, 256x256 body, persistent 256-workgroup grid, -2.8% to -5.2% time at about
  6.5 / 19 / 63 tiles per workgroup).
line 228 (E35): "On a dense GEMM at one workgroup per CU, pairing two tiles alone was 0.78% slower, and pairing with
  the peeled tail's prefetch aimed at the next tile was 0.69% faster than one tile per workgroup: the value of a
  persistent worker is the next tile's fill overlapping this tile's epilogue ..., not the launch it saves."

E36's FlyDSL kernel and E35's Turbo A6W4 kernel are not on this machine. The relation (a persistent dense grid with
and without the next tile's loads issued across the tile boundary, against one tile per workgroup) is measured on a
minimal bf16 Triton GEMM kept beside this check (dense_persist.py), one tile body, three grids:
  'one tile per workgroup' (grid = tiles),
  'persistent, nested loops' (grid-stride; each tile's K loop pipelined alone: persistence without carry),
  'persistent, flattened loop' (one software-pipelined loop over (tile, K block), epilogue on the last K block:
   the next tile's first loads are in flight during this tile's store: persistence with carry).
The persistent grid is the CU count times the one-tile kernel's occupancy (256 at 256x256, 512 at 128x128).
At 256x256 Triton's persistent bodies hit the register wall (nested: 256 VGPRs, 15 spills; flattened: 161 spills,
against 210 / 0 for one tile); at 128x128 none spills: those places are the fair race of the structures.
Axes: tiles per workgroup (E36's 6.5 / 19 / 63, and < 1 round), K steps per tile (8 at K=512 against 64 at K=4096:
the epilogue's share), tile size (256x256 against 128x128).
Ruler: kb.time_kernels on AKLR's gemm task at the place (A m x K, B N x K, bf16), cache flushed; accuracy against
the baseline's output.
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import dense_persist as dp

META = {"order": "moe__grouped_scheduling__06_6_persistent_grid_or_one_tile_per_workgr",
        "page": "moe/grouped_scheduling.md", "statements": [228]}
GEMM = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"
# (n, k, m, tile, persistent grid = CUs x the one-tile kernel's workgroups per CU: 1 at 256x256 (210 VGPRs), 2 at
# 128x128 (64 KiB LDS))
PLACES = [(3072, 512, 35840, 256, 256), (3072, 512, 104448, 256, 256), (3072, 512, 344064, 256, 256),
          (3072, 4096, 35840, 256, 256),
          (3072, 512, 35840, 128, 512), (3072, 512, 104448, 128, 512), (3072, 4096, 35840, 128, 512),
          (3072, 512, 4096, 128, 512)]
ONE, NEST, FLAT = "one tile per workgroup", "persistent, nested loops", "persistent, flattened loop (next tile's loads across the boundary)"
MODES = {ONE: 0, NEST: 1, FLAT: 2}


MIN_SNR_DB = 40.0  # a bf16 GEMM with fp32 accumulation reads ~50 dB against the baseline

def run():
    points, snrs = [], []
    by_nk = {}
    for n, k, m, tile, grid in PLACES:
        by_nk.setdefault((n, k), set()).add(m)
    for (n, k), ms in by_nk.items():
        task = kb.Task(kb.schema_text(GEMM, axes={"n": n, "k": k}, workloads=[{"m": m} for m in sorted(ms)]))
        for case in task.cases:
            m = int(case.split("=")[1])
            for tile, grid in [(t, g) for (n2, k2, m2, t, g) in PLACES if (n2, k2, m2) == (n, k, m)]:
                bk = 32 if tile == 256 else 64  # 256x256x64 in two stages needs 161 KiB of LDS
                runs = {label: kb_run(mode, tile, bk, grid) for label, mode in MODES.items()}
                control = (m, k, tile) == (35840, 512, 256)
                if control:
                    runs[ONE + " (2)"] = kb_run(0, tile, bk, grid)
                for label, fn in runs.items():
                    snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                    assert snr > MIN_SNR_DB, (case, tile, label, snr)
                    snrs.append(snr)
                t = kb.time_kernels(task, case, runs)
                tiles = -(-m // tile) * (n // tile)
                place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": f"{tile}x{tile}", "tiles": tiles,
                         "persistent_grid": grid, "tiles_per_worker": round(tiles / grid, 2), "k_steps": k // bk,
                         "dtype": "bf16"}
                points.append(kb.point(place, t[NEST], t[ONE], labels=(NEST, ONE), claim="tie", original=False,
                                       line=228, spills=dp.regs(1, tile, tile)[1]))
                # Triton's flattened loop is not a fair "carry" arm (its software pipeline of the conditional
                # epilogue loses even at 0 spills): recorded, no claim; line 236's form is raced in check_4
                points.append(kb.point(place, t[FLAT], t[ONE], labels=(FLAT, ONE), claim=None, original=False,
                                       line=228, spills=dp.regs(2, tile, tile)[1]))
                if control:
                    points.append(kb.point(place, t[ONE + " (2)"], t[ONE], labels=(ONE + " (2)", ONE),
                                           control=True, line=228))
    regs = ", ".join(f"mode {mo} tile {bm}: {dp.regs(mo, bm, bm)}" for mo in (0, 1, 2) for bm in (256, 128))
    return {"points": points, "finding": f"dense persistent grids on a bf16 Triton GEMM, SNR >= {min(snrs):.1f} dB "
                                         f"against the baseline; (regs, spills) {regs}"}


def kb_run(mode, tile, bk, grid):
    def run(*, a, b, trans_b, bias, out_dtype, out):
        assert trans_b and bias is None
        dp.launch(a, b, out, mode, grid=grid, BM=tile, BN=tile, BK=bk)
        return out
    return run

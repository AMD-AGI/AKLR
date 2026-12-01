"""attention/schedule_sync.md, section 10 "Pipelining and DMA", line 209:

"One in-order vmcnt for loads and stores: issue a prefetch before heavy partial stores, never after. (E30) Same
prefetch, before the stores +3.4%, a few instructions after them -2.4%."

E30's kernel (gpt-oss D=128 fused attention backward) is not on this machine, and no delivered kernel here issues a
prefetch next to a burst of partial stores inside its loop. The relation is general (one vmcnt counts loads and
stores in order on gfx950), so it is measured on a minimal FlyDSL probe (pfstore/kernel.py): a tile loop whose
next-tile loads are issued just before or just after S 16-byte partial stores per lane, with a dependent FMA chain
after the stores as the loads' cover. Both arms write the same bytes (checked equal before timing). Axes: waves per
SIMD (workgroups of 256 threads per CU: 1, 4), store burst S (2, 8, 16), cover after the stores (0, 32, 256 FMAs).
The compiler's waits depend on the loop entry (pfstore/kernel.py docstring): at entry with only loads in flight,
LLVM waits vmcnt(L-1..0) at the loop top in both orders (the stores drain anyway); with the prologue matched it
waits vmcnt(S+L-1..S) in the "before" order and vmcnt(L-1..0) "after" (read in the final ISA). Both are places.
The clock is AKLR's graph timer of the dense fp8 MLA decode task (only its clock is used).
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "attention__schedule_sync__10_10_pipelining_and_dma", "page": "attention/schedule_sync.md",
        "statements": [209]}

HERE = Path(__file__).resolve().parent
CLOCK_TASK = ("/exp/aklr/aklr/plugins/aiter/provider/mla/impls/flydsl/flash_mla_with_kvcache_fp8_e4m3_lse_has_block_table_has_"
              "cache_seqlens_kv_cache_float8_e4m3fn_query_length1_n_heads96_page_size1/a41fafa05ca8a272.json")
LOADS, CHAIN_A = 4, 16
# (workgroups per CU, stores S, FMA chain after the stores)
# (workgroups per CU, stores S, FMA chain after the stores, prologue matched to the back edge)
PLACES = [(1, 8, 32, True), (1, 2, 32, True), (1, 16, 32, True), (1, 8, 0, True), (1, 8, 256, True), (4, 8, 32, True),
          (1, 8, 32, False), (1, 16, 32, False)]
BEFORE = "next-tile load issued before the stores"
AFTER = "next-tile load issued right after the stores"


def run():
    import torch
    points = []
    task = kb.Task.of_file(CLOCK_TASK)
    probe = kb.load_dir(HERE / "pfstore")
    for per_cu, stores, chain_c, matched in PLACES:
        grid = 256 * per_cu
        tiles = 16
        x, y1 = probe.buffers(grid, tiles, LOADS, stores)
        y2 = torch.empty_like(y1)
        fb = probe.build(True, grid, tiles, LOADS, stores, CHAIN_A, chain_c, matched)
        fa = probe.build(False, grid, tiles, LOADS, stores, CHAIN_A, chain_c, matched)
        fb(x, y1)
        fa(x, y2)
        torch.cuda.synchronize()
        if not torch.equal(y1, y2):
            raise RuntimeError(f"the two orders wrote different partials at {per_cu}/CU S={stores} C={chain_c}")
        arms = {BEFORE: lambda: fb(x, y1), AFTER: lambda: fa(x, y2)}
        if (per_cu, stores, chain_c, matched) == PLACES[0]:
            arms[BEFORE + ", copy"] = lambda: fb(x, y1)
        times = kb.time_arms(task, arms)
        place = {"op": "probe_tile_loop", "workgroups_per_cu": per_cu, "waves_per_simd": per_cu, "stores_per_lane": stores,
                 "loads_per_lane": LOADS, "fma_after_stores": chain_c, "fma_before_stores": CHAIN_A, "tiles": tiles,
                 "loop_entry": "prologue stores matched (compiler waits vmcnt(S+L-1..S) before, vmcnt(L-1..0) after)" if matched
                 else "prologue loads only (compiler waits vmcnt(L-1..0) in both orders)"}
        points.append(kb.point(place, times[BEFORE], times[AFTER], labels=(BEFORE, AFTER), claim="a", line=209))
        if BEFORE + ", copy" in arms:
            points.append(kb.point(place, times[BEFORE], times[BEFORE + ", copy"], labels=(BEFORE, BEFORE + ", copy"),
                                   control=True, line=209))
        del x, y1, y2
    return {"points": points, "finding": "prefetch before vs right after a burst of stores in a tile loop"}

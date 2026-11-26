"""split_kv.md, section 4, line 177 (E38, E39, E40):
"Rows of unequal length, known only on the device: split the batch's summed steps evenly over `num_cu` persistent
CTAs ... On dense MLA decodes: (E38) one chunk size for all rows took 35% off the time of per-row chunk sizes, and the
exact split another 3%; (E40) the exact split took 24% off per-row chunks in a second kernel; (E39) ... 2 CTAs per CU
was slower on every shape."

Measured on the delivered FlyDSL dense MLA decode (fp8 KV, 96 heads, query length 1, page size 1, cache_seqlens
uniform in 1..112431, batch 8..112: E38/E40's own op and shape family). The delivered kernel is the middle rung of
E38's ladder: one chunk size for all rows, found on the device from the summed lengths, over rounds x 256 CTAs
(rounds 1/2/1/2/3/4 by batch). Arms, all built by make_variants.py:
  one chunk size, delivered grid       -- delivered
  per-row chunk sizes, same grid       -- perrow: each row nblk // rows chunks sized from its own length
  per-row chunk sizes, 2048 CTAs       -- perrow_2048 (E38's (rows, ceil(2048/rows)) base)
  one chunk size, 256 CTAs (1/CU)      -- grid_f1p0
  one chunk size, 512 CTAs (2/CU)      -- grid_f2p0
The exact even split (stream-K over steps, one partial per row segment) is not built here: no kernel on this machine
has it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as c

META = {"order": "attention__split_kv__04_4_grid_size_fill_the_cus_once_with_fat_w", "page": "attention/split_kv.md",
        "statements": [177]}
BATCHES = (8, 32, 64, 80, 96, 112)
ARMS = ("delivered", "perrow", "perrow_2048", "grid_f1p0", "grid_f2p0")


def run():
    points = []
    t = c.task()
    for b in BATCHES:
        case = c.case_of(t, b)
        ks = c.gated(t, case, ARMS)
        if b == 32:
            ks["delivered again"] = ks["delivered"]
        tm = kb.time_kernels(t, case, ks, baseline=False)
        r = c.delivered_rounds(b)
        uni = f"one chunk size for all rows, {r * c.NCU} CTAs"
        if b == 32:
            points.append(kb.point(c.place(b), tm["delivered again"], tm["delivered"],
                                   labels=(uni + " (again)", uni), control=True, line=177))
        if "perrow" in tm:
            points.append(kb.point(c.place(b, ctas=r * c.NCU), tm["delivered"], tm["perrow"],
                                   labels=(uni, f"per-row chunk sizes, {r * c.NCU} CTAs"), claim="a",
                                   original=True, line=177))
        if "perrow_2048" in tm:
            points.append(kb.point(c.place(b), tm["delivered"], tm["perrow_2048"],
                                   labels=(uni, "per-row chunk sizes, 2048 CTAs"), claim="a",
                                   original=True, line=177))
        if "perrow_2048" in tm and "perrow" in tm and r * c.NCU != 2048:
            pass
        if "grid_f1p0" in tm and "grid_f2p0" in tm:
            points.append(kb.point(c.place(b, chunking="one chunk size"), tm["grid_f1p0"], tm["grid_f2p0"],
                                   labels=("256 CTAs, 1 per CU", "512 CTAs, 2 per CU (2 rounds)"), claim="a",
                                   original=False, line=177))
    return {"points": points,
            "finding": "one device-computed chunk size for all rows vs per-row chunk sizes, and 1 vs 2 CTAs per CU, "
                       "on the delivered dense fp8 MLA decode at batch 8-112"}

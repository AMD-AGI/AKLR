"""gemm/correctness.md, section "3. Races: bitwise repetition, at the timing shape".

line 103 (E23, E24): "Test anything one workgroup hands to another (a split-K fold) where residency, timing and XCD
  placement change: on streams limited to part of the CUs (16 and 64), beside a second launch of the same kernel,
  with two input sets alternating between calls so that a stale partial always shows, and at a tile count that puts
  a tile's splits on different XCDs. Such a test caught partials stored without `sc0 sc1` on every launch, and on
  none when all splits of each tile ran on one XCD. Leaving out the `vmcnt(0)` before the counter or the fold loads'
  cache bits failed neither test, so keep what the ISA requires even when the test passes."
line 98 / 101 (E6): "Repeat at the shapes you time ... a race can also follow the tile count instead of K."

E24's HIP probe is not on this machine; fold_probe.hip rebuilds it: an fp32 split-K reduction, 8 splits, 256 lanes a
tile, an arrival counter (relaxed, agent scope) and the last arriver folding in split order; workgroup = split * T +
tile, so the splits of a tile share an XCD iff T % 8 == 0 (XCC_ID is read back to confirm). Four builds: all
required bits (clean), partial stores without `sc0 sc1`, no `vmcnt(0)` before the counter, fold loads without
`sc0 sc1`. Each cell: a warm launch, then 20 launches on the cell's stream, each output compared bitwise with the
clean build's output of the same inputs on the full GPU alone (outputs NaN-filled before each launch).
Readings: launches that differed, per cell (one reading a run).
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/exp")
import kbcheck as kb
from _common import probe, ruler_control

META = {"order": "gemm__correctness__03_3_races_bitwise_repetition_at_the_timing", "page": "gemm/correctness.md",
        "statements": [103, 98, 101]}
NAMES = {"fold_clean": "arrival fold, all ISA bits", "fold_no_store_sc": "arrival fold, partial stores without sc0 sc1",
         "fold_no_vmcnt": "arrival fold, no vmcnt(0) before the counter",
         "fold_no_load_sc": "arrival fold, fold loads without sc0 sc1"}


def run():
    res = probe({"fold_T": [16, 64, 85, 100, 128, 1024], "launches": 20, "nowait": []})
    points = []
    for r in res["fold"]:
        place = {"op": "split-K fold probe (fp32, 8 splits)", "tiles": r["T"], "tiles_with_splits_on_several_xcds":
                 r["tiles_split_across_xcds"], "variant": NAMES[r["variant"]], "stream": r["stream"], "inputs": r["inputs"]}
        orig = r["T"] in (64, 85) and r["inputs"] == "two sets alternating" and r["stream"] in ("full GPU", "64 CUs", "16 CUs")
        line = 103 if r["T"] in (64, 85) or r["variant"] != "fold_no_store_sc" else 98
        points.append(kb.value(place, [r["bad_launches"]], what=f"launches of {r['launches']} differing bitwise",
                               unit="launches", line=line, original=orig, bad_elements=r["bad_elements"]))
    points.append(ruler_control(103))
    bad = [r for r in res["fold"] if r["bad_launches"]]
    return {"points": points, "log": res["log"],
            "finding": "launches differing: " + "; ".join(f"T={r['T']} {r['variant']} {r['stream']} {r['inputs']}: "
                                                         f"{r['bad_launches']}/{r['launches']}" for r in bad)}

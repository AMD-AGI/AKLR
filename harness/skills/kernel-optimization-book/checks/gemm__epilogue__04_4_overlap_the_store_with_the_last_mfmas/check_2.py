"""gemm/epilogue.md, section 4, line 200:
"(field, E40) Moving a persistent bf16 kernel's C store into the next tile's K loop (N=28672, K=512) lost at m=4096
(118.7-121.4 against 111.8 us) and m=1024 (36.8-37.2 against 35.8) and read 57.2-57.7 against 58.0 at m=2048
(single bench-harness runs, not paired), so the store stays after the tile's own K loop."

Arms: the delivered persistent bf16 GEMM gemm_n28672_k512 (1bb4b87c023603b1, 256x256 head tiles, 8 waves, C staged
per wave through LDS in 4 passes of 32 rows), copied into n28672_defer/ with one knob added, _DEFER:
  _DEFER=0  C stored after the tile's own K loop (the delivered code path, unchanged)
  _DEFER=1  a head tile's last C pass (its last 32 of 128 rows per wave, E40's "epilogue pass 3") is staged into
            the wave's LDS slice after the tile's K loop as before, but its read-back and global stores go out in
            the next head tile's K loop, after K-block _DEFER_KB (0 or 3); the barrier after them waits for those
            stores too (exact vmcnt); the workgroup's last head tile drains it after the head loop. 254 VGPRs, no
            spills (240 delivered), as E40 reports for its arm. (Carrying the pass in registers as bf16 instead
            spilled 22-28 VGPRs and lost 20%: not used.)
At m=1024 the delivered plan gives each workgroup one head tile and one tail item, so there is no next head tile
to defer into; m=1024 is not tested.
"""
import sys

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas", "page": "gemm/epilogue.md",
        "statements": [200]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n28672_k512/1bb4b87c023603b1.json"


def variant(defer, after_kb=0):
    mod = kb.load_dir(HERE / "n28672_defer")
    mod._DEFER = defer
    mod._DEFER_KB = after_kb
    return mod.run


def run():
    points, notes = [], []
    after = "C store after the tile's own K loop (delivered)"
    deferred = "last C pass's store deferred into the next tile's K loop, after K-block 0"
    deferred3 = "last C pass's store deferred into the next tile's K loop, after K-block 3"
    for m in (2048, 3072, 4096, 6144, 8192, 16384):
        task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {after: variant(0), deferred: variant(1, 0), deferred3: variant(1, 3)}
        for label, fn in arms.items():
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            notes.append(f"m={m} {label}: SNR {snr:.1f} dB")
            assert snr > 80, (m, label, snr)
        if m == 4096:
            arms[after + " (same arm, control)"] = arms[after]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 28672, "k": 512, "m": m, "dtype": "bf16",
                 "kernel": "gemm_n28672_k512 persistent, 256x256 head tiles"}
        points.append(kb.point(place, t[after], t[deferred], labels=(after, deferred), claim="a",
                               original=m in (2048, 4096), line=200))
        points.append(kb.point(place, t[after], t[deferred3], labels=(after, deferred3), claim="a",
                               original=m in (2048, 4096), line=200))
        if m == 4096:
            points.append(kb.point(place, t[after], t[after + " (same arm, control)"],
                                   labels=(after, after + " (same arm, control)"), control=True, line=200))
    return {"points": points, "notes": notes,
            "finding": "deferring the persistent kernel's C store into the next tile's K loop against storing "
                       "after the tile's own loop"}

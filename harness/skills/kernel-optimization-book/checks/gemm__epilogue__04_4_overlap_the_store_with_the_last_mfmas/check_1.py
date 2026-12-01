"""gemm/epilogue.md, section 4 "Overlap the store with the last MFMAs".

line 175: "Issue them row-tile by row-tile and put each row-tile's store after the *next* row-tile's MFMAs.
  (field, E20) Distance 1 was best on a grouped GEMM; 2 and 4 were worse."
line 183: "The ceiling is one K-block of MFMAs. (field, E20) That recovered an estimated 10% of the store cost on a
  grouped weight-gradient GEMM with 32 K-blocks per tile (+0.7-1.1%). (field, E31) ... +0.02%, within noise."
line 186: "(field, E39) On bf16 GEMMs at m 1024-4096, overlapping the store with the last K slice paid; ... at N=3584,
  K=512, staging C one row group at a time through the stage the last K slice freed, together with an exact-vmcnt
  correction, gained +2.5% (m=4096 +7.9%, m=2048 +4.4%). Double-buffering that staging ... +0.16% more ..."

Arms are knobs of the delivered bf16 GEMM gemm_n3584_k512 (ecae7e3c4af063b2), copied unchanged into n3584_k512/
and, with only _N / _K changed, into n3584_k2048/ and n7168_k512/. One knob was added to each copy, NOST: the C
store is kept in the code but runs only in a workgroup id that is never launched, a timing control for the store's
cost (its output is wrong and it is not accuracy-checked; it is never compared as a kernel).

  OVL=1        last K slice multiplied one 16-row group at a time, each group's C staged through LDS (the freed
               stage) and stored while the next group multiplies (the delivered m=2048/4096 structure); ODB=1 adds
               the double-buffered staging without write barriers.
  OVL=0        the same loop, C staged through LDS and stored after the last MFMA.
  CDIR=1 CDOV=d+1  C from registers, last K slice by row group, group i stored after group i+d's MFMAs
               (d = 0: right after its own; the delivered m=1024 structure is d = 0).
  CDIR=1 CDOV=0    C from registers, stored after the last MFMA.
"""
import sys
import types

sys.path.insert(0, "/exp")
from pathlib import Path

import kbcheck as kb

META = {"order": "gemm__epilogue__04_4_overlap_the_store_with_the_last_mfmas", "page": "gemm/epilogue.md",
        "statements": [175, 183, 186]}

HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n3584_k512/ecae7e3c4af063b2.json"


def variant(n, k, m, cfg_m=None, **over):
    """The kernel copy for (n, k) with the delivered configuration of row cfg_m (default m), knobs overridden."""
    mod = kb.load_dir(HERE / f"n{n}_k{k}")
    base = dict(mod._CONFIGS[cfg_m or m])
    for key, v in over.items():
        if v is None:
            base.pop(key, None)
        else:
            base[key] = v
    mod._CONFIGS = types.MappingProxyType({m: types.MappingProxyType(base)})
    return mod.run


def run():
    points, notes = [], []

    def place_of(n, k, m, tile_cfg):
        return {"op": "gemm", "n": n, "k": k, "m": m, "dtype": "bf16", "kernel": "gemm_n3584_k512 builder",
                "tile_config": tile_cfg}

    def measure(n, k, m, arms, cfg_m=None, checked=None):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        for label, fn in arms.items():
            if checked is not None and label not in checked:
                continue
            snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
            notes.append(f"n={n} k={k} m={m} {label}: SNR {snr:.1f} dB")
            assert snr > 80, (n, k, m, label, snr)  # the delivered kernel reads 89-93 dB at these cases
        return kb.time_kernels(task, case, arms)

    # LDS-staged overlap with the last K slice (line 186), store cost control (line 183)
    for n, k, m, cfg_m, original in ((3584, 512, 2048, None, True), (3584, 512, 4096, None, True),
                                     (3584, 2048, 4096, None, False), (7168, 512, 4096, None, False),
                                     (3584, 512, 1024, 2048, False), (3584, 512, 1024, None, False)):
        if cfg_m is None and m == 1024:  # the delivered m=1024 row: 128x128 tile, 4 waves, register store
            arms = {"LDS-staged C, last slice overlapped (OVL)": variant(n, k, m, CDIR=0, CDOV=0, OVL=1),
                    "LDS-staged C after the last MFMA": variant(n, k, m, CDIR=0, CDOV=0),
                    "no C store (control)": variant(n, k, m, CDIR=0, CDOV=0, NOST=1),
                    "register C, row group stored after its own MFMAs (d0)": variant(n, k, m),
                    "register C, after the next row group's MFMAs (d1)": variant(n, k, m, CDOV=2),
                    "register C, after 2 more row groups (d2)": variant(n, k, m, CDOV=3),
                    "register C, after 3 more row groups (d3)": variant(n, k, m, CDOV=4),
                    "register C after the last MFMA": variant(n, k, m, CDOV=0)}
            tile = "128x128, 4 waves (delivered m=1024 row)"
        else:
            arms = {"LDS-staged C, last slice overlapped, double-buffered (OVL+ODB)": variant(n, k, m, cfg_m),
                    "LDS-staged C after the last MFMA": variant(n, k, m, cfg_m, OVL=0, ODB=0),
                    "no C store (control)": variant(n, k, m, cfg_m, OVL=0, ODB=0, NOST=1),
                    "LDS-staged C after the last MFMA (same arm, control)": None}
            arms["LDS-staged C after the last MFMA (same arm, control)"] = arms["LDS-staged C after the last MFMA"]
            if m == 2048 and n == 3584 and k == 512 and cfg_m is None:
                arms["LDS-staged C, last slice overlapped, single buffer (OVL)"] = variant(n, k, m, cfg_m, ODB=0)
            if m == 4096 and n == 3584 and k == 512:
                arms["register C, row group stored after its own MFMAs (d0)"] = variant(n, k, m, OVL=0, ODB=0,
                                                                                         CDIR=1, CDOV=1)
                arms["register C, after the next row group's MFMAs (d1)"] = variant(n, k, m, OVL=0, ODB=0,
                                                                                     CDIR=1, CDOV=2)
                arms["register C, after 2 more row groups (d2)"] = variant(n, k, m, OVL=0, ODB=0, CDIR=1, CDOV=3)
                arms["register C after the last MFMA"] = variant(n, k, m, OVL=0, ODB=0, CDIR=1)
            tile = "128x224, 8 waves (delivered m=2048 row)" if (cfg_m or m) == 2048 else \
                "256x224, 8 waves (delivered m=4096 row)"
        checked = [x for x in arms if "control" not in x]
        t = measure(n, k, m, arms, cfg_m, checked)
        place = place_of(n, k, m, tile)
        ovl = next(x for x in t if x.startswith("LDS-staged C, last slice overlapped"))
        after, nost = "LDS-staged C after the last MFMA", "no C store (control)"
        points.append(kb.point(place, t[ovl], t[after], labels=(ovl, after), claim="a", original=original,
                               line=186))
        # line 183: the share of the store's cost (after - no store) that the overlap recovers
        cost = [x - y for x, y in zip(t[after], t[nost])]
        rec = [100.0 * (x - y) / c if c > 0 else float("nan") for x, y, c in zip(t[after], t[ovl], cost)]
        points.append(kb.value(place, [100.0 * c / x for c, x in zip(cost, t[after])],
                               what="C store cost, % of the no-overlap kernel (LDS-staged after - no store)",
                               unit="%", line=183))
        points.append(kb.value(place, rec, what="share of the store cost the overlap recovers", unit="%",
                               claimed=10.0, line=183))
        points.append(kb.point(place, t[nost], t[after], labels=(nost, after), claim=None, line=183))
        # line 183, the ceiling: the overlap's gain against one K slice's share of the no-store kernel (BK = 64)
        kblock = [y / (k // 64) for y in t[nost]]
        points.append(kb.value(place, [100.0 * (x - y) / kb_ for x, y, kb_ in zip(t[after], t[ovl], kblock)],
                               what="overlap gain, % of one K slice's time (no-store kernel time / (K/64))",
                               unit="%", claimed=100.0, tolerance_pct=25.0, line=183))
        if "LDS-staged C, last slice overlapped, single buffer (OVL)" in t:
            single = "LDS-staged C, last slice overlapped, single buffer (OVL)"
            points.append(kb.point(place, t[ovl], t[single], labels=(ovl, single), claim="a", line=186))
        if "LDS-staged C after the last MFMA (same arm, control)" in t:
            c2 = "LDS-staged C after the last MFMA (same arm, control)"
            points.append(kb.point(place, t[after], t[c2], labels=(after, c2), control=True, line=186))
        d1 = "register C, after the next row group's MFMAs (d1)"
        if d1 in t:  # line 175: distance 1 best
            for other in ("register C, row group stored after its own MFMAs (d0)",
                          "register C, after 2 more row groups (d2)", "register C, after 3 more row groups (d3)",
                          "register C after the last MFMA"):
                if other in t:
                    points.append(kb.point(place, t[d1], t[other], labels=(d1, other), claim="a", line=175))
            d0 = "register C, row group stored after its own MFMAs (d0)"
            points.append(kb.point(place, t[d0], t["register C after the last MFMA"],
                                   labels=(d0, "register C after the last MFMA"), claim=None, line=183))
    return {"points": points, "notes": notes,
            "finding": "LDS-staged overlap of the C store with the last K slice wins on 128-256 x 224 tiles at "
                       "m 2048-4096 (N 3584 / 7168, K 512 / 2048), shrinking with K; on register-stored C the "
                       "store distance 0 is best and each further row group of distance costs"}

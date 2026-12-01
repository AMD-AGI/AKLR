"""gemm/grid_pricing.md section 2, line 143 (E38): "At a full round a split can instead keep the workgroup count
and widen the tile ... 32x32/split1 and 64x64/split4 both launch four workgroups ... race it. On narrow-N bf16
GEMMs at a full round of 256 workgroups ... at N=64, K=4096, m=4096, 64x64 tiles with split 4 replaced 32x32
tiles with split 1 -- 10.99 -> 10.41 us ... It lost at N=64, m=1024 (6.98 against 5.61) ... At N=64, m=2048 ...
no clear gain."

Arms from the delivered N64 K4096 kernel (1ceb094e60e8e93a, copied unchanged to n64_base/), one module per arm
with its table set before the first call:
  ring 32x32 whole K   _build_gemm 32x32 tile, 4 waves each streaming K/4 through a private ring (BK 64, 4 stages)
                       -- the E38 head's tile and WG count (m/32 * 2 workgroups)
  fold 64x64 split 4   _build_fold (64, 64, 4, 6): the delivered m=4096 path, m/64 * 4 workgroups (same count)
  fold 32x64 split 2   _build_fold (32, 64, 2, 6): same count, half the K split
  fold 128x64 split 8  _build_fold (128, 64, 8, 6): same count, deeper split
  delivered ring row   at m 1024 and 2048 the delivered kernel itself (its table: 16x16 tile 8 waves BK128 / 32x16 tile
                       4 waves BK64), the incumbent E38's fold lost to or tied
"""
import os
import sys

sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "gemm__grid_pricing__02_2_split_k_gate_on_wave_quantization_then", "page": "gemm/grid_pricing.md",
        "statements": [143]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n64_k4096/1ceb094e60e8e93a.json"
PLACES = [(4096, [1024, 2048, 4096, 8192]), (16384, [4096])]
ARMS = {
    "ring 32x32 whole K": ({1 << 30: (32, 32, 64, 4, 4, 11)}, None),
    "fold 64x64 split 4": ({}, (64, 64, 4, 6)),
    "fold 32x64 split 2": ({}, (32, 64, 2, 6)),
    "fold 128x64 split 8": ({}, (128, 64, 8, 6)),
}


def arm(configs, fold):
    mod = kb.load_dir(os.path.join(HERE, "n64_base"))
    mod._CONFIGS = dict(configs)
    if fold is not None:
        mod._FOLD = fold
    return mod.run


def run():
    points, notes = [], []
    for k, ms in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 64, "k": k}, workloads=[{"m": m} for m in ms]))
        for case in task.cases:
            m = int(float(case.split("=")[1]))
            arms = {label: arm(*spec) for label, spec in ARMS.items()}
            if k == 4096 and m < 4096:  # the delivered table row at this m (private ring, 16x16 or 32x16 tile, 8/4 waves)
                arms["delivered ring row"] = kb.load_impl(TEMPLATE).run
            ok = {}
            for label, fn in arms.items():
                try:
                    snr = kb.accuracy(task, fn, case)["out"]["snr_db"]
                except Exception as exc:  # a table row the builder refuses at this shape
                    notes.append(f"k={k} m={m} {label}: {type(exc).__name__}")
                    continue
                notes.append(f"k={k} m={m} {label} snr {snr:.1f}")
                if snr >= 45.0:  # the delivered kernel itself reads 48-49 dB against the baseline here (bf16 rounding)
                    ok[label] = fn
            times = kb.time_kernels(task, case, ok)
            place = {"op": "gemm", "n": 64, "k": k, "m": m, "workgroups": m // 32 * 2}
            ring = "ring 32x32 whole K"
            if m == 4096 and k == 4096:
                points.append(kb.point(dict(place, control=True), times[ring], times[ring],
                                       labels=(ring, ring + " again"), control=True, line=143))
            claim = "a" if (k, m) == (4096, 4096) else None
            for other in ("fold 64x64 split 4", "fold 32x64 split 2", "fold 128x64 split 8"):
                if other in ok and ring in ok:
                    points.append(kb.point(place, times[other], times[ring], labels=(other, ring),
                                           claim=claim if other == "fold 64x64 split 4" else None,
                                           original=(m == 4096 and k == 4096 and other == "fold 64x64 split 4"),
                                           line=143))
            if "delivered ring row" in ok and "fold 64x64 split 4" in ok:
                # E38: "It lost ... at N=64, m=1024 (6.98 against 5.61) ... At N=64, m=2048 ... no clear gain"
                points.append(kb.point(place, times["fold 64x64 split 4"], times["delivered ring row"],
                                       labels=("fold 64x64 split 4", "delivered private-ring row"),
                                       claim={1024: "b", 2048: "tie"}[m], line=143))
    return {"points": points, "finding": "; ".join(notes)}


if __name__ == "__main__":
    r = run()
    for p in r["points"]:
        print(p["place"], p["labels"], round(p["a_median"], 2), round(p["b_median"], 2), p["winner"], p["claim"])
    print(r["finding"])

"""gemm/grid_pricing.md, section 5 "K granularity: the MFMA decides what a K-tail can save", line 290 (E19, E45):

"A bigger MFMA shape is not a throughput lever. ... Swapping only the main-loop MFMA of that grouped GEMM was
0.8-3.0% slower on 12 of 12 shapes. Use the larger shape to fix K granularity, not to go faster, or to fit a tile
in the register file: (E45) on a bf16 GEMM (N=6144, K=1536, m=4096) a 256x384 tile ... fitted with 32x32x16 and C
staged through LDS in two halves ... brought it to the library's time (63.86-63.90 against 63.94 us, 254 VGPRs).
32x32x16 tiles lost at m 512-2048."

Arms: the delivered gemm_n6144_k1536 builder (FlyDSL, bf16) has an MFMA32 knob; mfma/kernel.py is that builder
with n and k taken from the inputs and a make_run(row, **opts) entry, so the same tile, pipeline and options run
with v_mfma_f32_16x16x32_bf16 or v_mfma_f32_32x32x16_bf16 and nothing else changed (accumulator VGPRs per wave
are equal for a given warp tile). E19's fp8 grouped GEMM is not on this machine; the relation is measured on bf16.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "gemm__grid_pricing__05_5_k_granularity_the_mfma_decides_what_a_",
        "page": "gemm/grid_pricing.md", "statements": [290]}

TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n6144_k1536/d98f240e6ff6c6bb.json"
HERE = Path(__file__).resolve().parent
OPTS = dict(DMA_AT=1, A_FIRST=True, READ_ORDER=True, SOFF=True)
BIG = ((256, 384, 64, 2, 2, 4), dict(MFMA32=True, C_SPLIT=2, SWZ_SHIFT=1, DMA_AT=1, EARLY=True, SOFF=True))

# (n, k, m, tile row): the same tile with each atom
PLACES = [
    (6144, 1536, 4096, (128, 128, 64, 4, 2, 2)),   # original shape, 1536 tiles, 24 K steps
    (6144, 1536, 1024, (128, 128, 64, 4, 2, 2)),   # 384 tiles
    (6144, 1536, 256, (128, 128, 64, 4, 2, 2)),    # 96 tiles < 256 CUs
    (6144, 512, 4096, (128, 128, 64, 4, 2, 2)),    # 8 K steps
    (2048, 7168, 1024, (128, 128, 64, 4, 2, 2)),   # 112 K steps, 128 tiles
    (6144, 1536, 4096, (64, 64, 64, 4, 2, 2)),     # 32x32 warp tile: one accumulation chain with 32x32x16, four with 16x16x32
]


def tile_name(row):
    return f"{row[0]}x{row[1]}x{row[2]} tile, {row[3]} stages, {row[4]}x{row[5]} waves"


def run():
    mod = kb.load_dir(HERE / "mfma")
    delivered = kb.load_impl(TEMPLATE)
    points, notes = [], []
    tasks = {}
    for n, k, m, row in PLACES:
        task = tasks.get((n, k, m)) or kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        tasks[(n, k, m)] = task
        case = f"m={m}"
        a16 = mod.make_run(row, **OPTS)
        a32 = mod.make_run(row, MFMA32=True, **OPTS)
        arms = {"16x16x32": a16, "32x32x16": a32}
        orig = (n, k, m, row[0]) == (6144, 1536, 4096, 128)
        if orig:
            arms["16x16x32 again"] = a16
        for label, fn in arms.items():
            acc = kb.accuracy(task, fn, case)["out"]
            notes.append(f"n={n} k={k} m={m} {tile_name(row)} {label}: snr {acc['snr_db']:.1f} dB")
            assert acc["snr_db"] > 40, (label, acc)
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": n, "k": k, "m": m, "tile": tile_name(row)}
        points.append(kb.point(place, t["16x16x32"], t["32x32x16"],
                               labels=("16x16x32 bf16 MFMA", "32x32x16 bf16 MFMA, same tile"),
                               claim="a", original=False, line=290))
        if orig:
            points.append(kb.point(place, t["16x16x32"], t["16x16x32 again"],
                                   labels=("16x16x32 bf16 MFMA", "same arm again"), control=True, line=290))
    # E45: the delivered 256x384 32x32x16 tile against the library (aiter's baseline) at m 4096, and that same
    # tile at m 512-2048 where the page says it lost
    for m in (4096, 2048, 1024, 512):
        task = tasks.get((6144, 1536, m)) or kb.Task(kb.schema_text(TEMPLATE, axes={"n": 6144, "k": 1536},
                                                                    workloads=[{"m": m}]))
        case = f"m={m}"
        big = delivered.run if m == 4096 else mod.make_run(BIG[0], **BIG[1])
        acc = kb.accuracy(task, big, case)["out"]
        notes.append(f"m={m} 256x384 32x32x16: snr {acc['snr_db']:.1f} dB")
        assert acc["snr_db"] > 40, acc
        t = kb.time_kernels(task, case, {"big": big}, baseline=True)
        place = {"op": "gemm", "n": 6144, "k": 1536, "m": m, "tile": "256x384x64, 2 stages, 2x4 waves, C via LDS in two halves"}
        points.append(kb.point(place, t["big"], t["baseline"],
                               labels=("256x384 tile, 32x32x16 MFMA (delivered row)", "library (aiter baseline)"),
                               claim=("tie" if m == 4096 else "b"), original=(m == 4096), line=290))
    return {"points": points, "notes": notes,
            "finding": "same tile, 16x16x32 vs 32x32x16 bf16 MFMA on the delivered gemm_n6144_k1536 builder"}

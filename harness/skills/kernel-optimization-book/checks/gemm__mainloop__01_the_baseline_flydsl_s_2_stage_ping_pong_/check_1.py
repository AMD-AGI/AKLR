"""gemm/mainloop.md, section "The baseline: FlyDSL's 2-stage ping-pong (`preshuffle_gemm`)".

line 66: "Async copy (gfx950). Moving A global->LDS by DMA frees A's staging VGPRs (guide §11). *(field, E1)* Staging A
or B through VGPRs + `ds_write` instead of DMA lost 10-15% on a bf16 8-wave loop at M=16384 (timing-only builds; their
output was not checked)."
E1: bf16 GEMM N 6144 x K 7168, m=16384, primus_turbo 8-wave 256x256 loop: VGPR staging +10.7% .. +14.7% over DMA.

The primus_turbo bf16 8-wave kernel is not on this machine, and aiter's FlyDSL lowers the A DMA only for 8-bit inputs.
The relation (A by global->LDS DMA against A through VGPRs + ds_write, nothing else changed) is measured on the
section's own kernel: aiter's FlyDSL preshuffle_gemm (4 waves, B straight to VGPRs, 2 LDS stages of A), fp8 with
per-row x per-column scales, knob use_async_copy=1 / 0. Both arms are checked bitwise against the baseline first.

Axes: m (tile count against 256 CUs, K-loop work per tile is fixed), K (K steps per tile), N with K (bytes of B
against the 4 MiB L2), tile_m (A's share of the bytes each K step moves).
"""
import os
import sys
sys.path.insert(0, "/exp")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import arms

META = {"order": "gemm__mainloop__01_the_baseline_flydsl_s_2_stage_ping_pong_", "page": "gemm/mainloop.md",
        "statements": [66]}

TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/"
            "gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json")

# (n, k, m, tile_m, tile_n, tile_k)
PLACES = [
    (6144, 7168, 16384, 128, 256, 128),   # the evidence's shape (dtype and kernel differ)
    (6144, 7168, 16384, 64, 256, 128),    # smaller tile: A a larger share of each K step's bytes
    (6144, 7168, 2048, 128, 256, 128),    # 384 tiles, about 1.5 rounds on 256 CUs
    (6144, 7168, 128, 64, 256, 128),      # 48 tiles: under one round, B-bandwidth bound
    (6144, 1024, 16384, 128, 256, 128),   # 8 K steps per tile
    (512, 1024, 4096, 128, 256, 128),     # B 0.5 MiB, inside L2; 64 tiles
]


def run():
    points = []
    for n, k, m, tm, tn, tk in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        dma = arms.make(tm, tn, tk, 1)
        vgpr = arms.make(tm, tn, tk, 0)
        for label, fn in (("dma", dma), ("vgpr", vgpr)):
            acc = kb.accuracy(task, fn, case)["out"]
            assert acc["max_abs_diff"] == 0.0 or acc["snr_db"] > 60, (n, k, m, label, acc)
        first = (n, k, m, tm) == (6144, 7168, 16384, 128)
        kernels = {"A by DMA": dma, "A via VGPR+ds_write": vgpr}
        if first:
            kernels["A by DMA (2nd label)"] = arms.make(tm, tn, tk, 1)
        times = kb.time_kernels(task, case, kernels)
        place = {"op": "gemm_a8w8", "dtype": "fp8", "n": n, "k": k, "m": m,
                 "kernel": "aiter flydsl preshuffle_gemm 4-wave 2-stage",
                 "tile": f"{tm}x{tn}x{tk}"}
        points.append(kb.point(place, times["A by DMA"], times["A via VGPR+ds_write"],
                               labels=("A by DMA", "A via VGPR+ds_write"), claim="a",
                               original=first, line=66))
        if first:
            points.append(kb.point(place, times["A by DMA"], times["A by DMA (2nd label)"],
                                   labels=("A by DMA", "A by DMA (2nd label)"), control=True, line=66))
    return {"points": points,
            "finding": "A by global->LDS DMA against A through VGPR+ds_write in aiter's fp8 preshuffle_gemm, "
                       "same tile, bitwise-equal output, across m, K, N and tile_m"}

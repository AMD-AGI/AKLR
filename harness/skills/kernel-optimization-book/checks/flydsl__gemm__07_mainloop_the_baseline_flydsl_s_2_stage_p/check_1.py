"""flydsl/gemm.md, section "mainloop The baseline: FlyDSL's 2-stage ping-pong (`preshuffle_gemm`)", line 137 (unmarked):

  "FlyDSL's 8-wave and fp8 4-wave kernels default to 256x256 tiles (`BLOCK_M`, `BLOCK_N`); `fp4_gemm_4wave.py` fixes
   256x256."

The FlyDSL repo files the line names (fp8_gemm_8wave.py, fp8_gemm_4wave.py, fp4_gemm_4wave.py) are not on this
machine; aiter's copy of the 8-wave fp8 kernel is (aiter/ops/flydsl/kernels/gemm_a8w8_8wave.py, compile_fp8_gemm_8w
defaults BLOCK_M = BLOCK_N = 256; the launcher accepts BLOCK_M % 128 == 0, BLOCK_N % 256 == 0, LDS 256*(BM+BN)).
The line is a description of code; what an author would act on is the default itself. This check races the default
256x256 against the only other tile the launcher fits in LDS at BLOCK_N = 256, 128x256, across the tile count
against 256 CUs (fewer than 256 tiles / one round / several rounds) and K steps.
Claim per point: the default (256x256, arm a) is the faster one.
"""
import math
import sys
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__07_mainloop_the_baseline_flydsl_s_2_stage_p", "page": "flydsl/gemm.md",
        "statements": [137]}
# aiter's fp8 (per-token / per-channel scale, preshuffled B) template; shapes chosen whose baseline module is built
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/"
            "2d5f180c8ce22cf3.json")
SNR_MIN = 30.0


def arm(block_m, block_n):
    from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave import flydsl_8wave_gemm_a8

    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        flydsl_8wave_gemm_a8(a, b, a_scale, b_scale, out, block_m, block_n)
    return run


WIDE = "fp8 8-wave, 256x256 tile (default)"
NARROW = "fp8 8-wave, 128x256 tile"
PLACES = [  # (m, n, k)
    (8192, 8192, 4096),   # 1024 vs 2048 tiles: 4 vs 8 rounds on 256 CUs
    (8192, 4096, 2048),   # 512 vs 1024 tiles, short K (16 K steps)
    (4096, 4096, 4096),   # 256 tiles = one round vs 512 = two rounds
    (2048, 8192, 4096),   # 256 tiles = one round vs 512 = two rounds, at 2x the N of the place above
    (1024, 8192, 4096),   # 128 vs 256 tiles: the narrow tile fills the CUs in one round
    (2048, 4096, 4096),   # 128 vs 256 tiles, other N
    (512, 8192, 4096),    # 64 vs 128 tiles: both under one round
    (256, 8192, 4096),    # 32 vs 64 tiles
    (512, 16384, 4096),   # 128 vs 256 tiles, B = 64 MiB
]


def run():
    points, snrs = [], {}
    for i, (m, n, k) in enumerate(PLACES):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        assert case == f"m={m}", case
        arms = {WIDE: arm(256, 256), NARROW: arm(128, 256)}
        if i == 0:
            arms[WIDE + " (control copy)"] = arm(256, 256)
        for lab, r in arms.items():
            acc = kb.accuracy(task, r, case)["out"]
            assert acc.get("snr_db", 0) >= SNR_MIN, (lab, m, n, k, acc)
            snrs[f"{m}x{n}x{k} {lab}"] = round(acc["snr_db"], 1)
        times = kb.time_kernels(task, case, arms)
        place = {"op": "gemm_a8w8", "m": m, "n": n, "k": k, "waves": 8,
                 "tiles_256x256": math.ceil(m / 256) * math.ceil(n / 256),
                 "tiles_128x256": math.ceil(m / 128) * math.ceil(n / 256)}
        points.append(kb.point(place, times[WIDE], times[NARROW], labels=(WIDE, NARROW), claim="a",
                               original=False, line=137))
        if i == 0:
            points.append(kb.point(place, times[WIDE], times[WIDE + " (control copy)"],
                                   labels=(WIDE, WIDE + " (control copy)"), control=True, line=137))
    print(snrs)
    return {"points": points, "finding": "fp8 8-wave default 256x256 vs 128x256 tile; min SNR "
            + str(min(snrs.values()))}

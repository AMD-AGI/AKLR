"""flydsl/gemm.md, section "mainloop §1 Two large-tile loop designs — race them, do not pick by rule", line 142
(unmarked, no evidence):

  "FlyDSL's `fp8_gemm_8wave.py` has the 8-wave structure (512 threads, eight LDS buffers). Its `fp8_gemm_4wave.py` and
   `fp4_gemm_4wave.py` are the 4-wave design with a compiled K loop: 2×2 waves, an 8-buffer, depth-2 LDS ping-pong,
   and one inline-asm block per MFMA to keep the accumulator in AGPRs."

The line describes code. The FlyDSL repo files it names are not on this machine (FlyDSL 0.5.0 is installed as a
package without examples). aiter carries a FlyDSL-derived copy of the 8-wave fp8 kernel
(aiter/ops/flydsl/kernels/gemm_a8w8_8wave.py, "Copyright (c) 2025 FlyDSL Project Contributors") and its own 4-wave
kernel of the same design family, INT8 only (aiter/ops/flydsl/kernels/gemm_a8w8_int8_4wave.py). Part 1 reads both
sources and asserts what the line says about the structure. Part 2 races the two loop designs (the section's own
instruction): fp8 8-wave (256x256) against int8 4-wave (2x2 waves, 256x256) at the same m, n, k and the same bytes
(gfx950: fp8 and int8 dense MFMA peaks are equal). The int8 arm reads the fp8 task's tensors viewed as int8 (its
output values are then meaningless; its time does not depend on them); its correctness is checked separately on
int8 inputs against a torch reference (SNR >= 40 dB; measured ~55.6 dB, bf16 rounding). This is a cross-dtype race of
two kernels, not two knobs of one: a winner shows the design and its schedule together.
Claim per point: none (the section says race, do not pick by rule); claim='a' (8-wave faster) is given only to read
off agreement.
"""
import math
import re
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

META = {"order": "flydsl__gemm__08_mainloop_1_two_large_tile_loop_designs_r", "page": "flydsl/gemm.md",
        "statements": [142]}
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/"
            "2d5f180c8ce22cf3.json")
SNR_MIN_FP8 = 30.0
SNR_MIN_I8 = 40.0
EIGHT = "fp8 8-wave (512 threads, 256x256, K loop unrolled)"
FOUR = "int8 4-wave (2x2 waves, 256x256, compiled K loop, AGPR asm MFMA)"
PLACES = [  # (m, n, k)
    (8192, 8192, 4096),   # 1024 tiles: 4 rounds on 256 CUs
    (4096, 4096, 4096),   # 256 tiles: one round
    (2048, 4096, 4096),   # 128 tiles: half the CUs idle
    (512, 8192, 4096),    # 64 tiles
    (8192, 4096, 1024),   # 512 tiles, short K (8 K steps of 128)
    (4096, 4096, 16384),  # 256 tiles, long K (128 K steps): the 8-wave code grows with K
]


def structure():
    import aiter.ops.flydsl.kernels as kd
    root = Path(kd.__file__).parent
    s8 = (root / "gemm_a8w8_8wave.py").read_text()
    s4 = (root / "gemm_a8w8_int8_4wave.py").read_text()
    f = {}
    f["8w_block_512"] = "known_block_size=[512, 1, 1]" in s8
    struct8 = s8[s8.index("@fx.struct"):s8.index("@flyc.kernel")]
    f["8w_lds_arrays"] = len(re.findall(r"fx\.Array\[", struct8))
    f["8w_k_loop_unrolled"] = "for k in range_constexpr(K_ITERS - 2)" in s8
    f["4w_waves"] = int(re.search(r"^N_WAVES = (\d+)", s4, re.M).group(1))
    f["4w_grid_2x2"] = "wave_m = wave_id // 2" in s4 and "wave_n = wave_id % 2" in s4
    struct4 = s4[s4.index("@fx.struct"):s4.index("@flyc.kernel")]
    f["4w_lds_arrays"] = len(re.findall(r"fx\.Array\[", struct4))
    f["4w_compiled_k_loop"] = bool(re.search(r"for pair, state in range\(", s4))
    f["4w_mfma_asm_agpr"] = '"=a,v,v"' in s4 and "v_mfma_i32_16x16x64_i8" in s4
    return f


def fp8_8wave():
    from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_8wave import flydsl_8wave_gemm_a8

    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        flydsl_8wave_gemm_a8(a, b, a_scale, b_scale, out, 256, 256)
    return run


def int8_4wave():
    import torch
    from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import (run_gemm_a8w8_bpreshuffle_4wave,
                                                              default_4wave_kernel_name)

    def run(*, a, b, a_scale, b_scale, trans_b, bias, out_dtype, out):
        m, k = a.shape
        n = b.shape[0]
        run_gemm_a8w8_bpreshuffle_4wave(a.view(torch.int8), b.view(torch.int8).reshape(n, k),
                                        a_scale, b_scale, out, default_4wave_kernel_name(m, n, k))
    return run


def int8_snr(m, n, k):
    import torch
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.flydsl.gemm_a8w8_bpreshuffle_4wave import (run_gemm_a8w8_bpreshuffle_4wave,
                                                              default_4wave_kernel_name)
    g = torch.Generator(device="cuda").manual_seed(0)
    a = torch.randint(-8, 8, (m, k), dtype=torch.int8, device="cuda", generator=g)
    b = torch.randint(-8, 8, (n, k), dtype=torch.int8, device="cuda", generator=g)
    sa = torch.rand(m, 1, device="cuda", generator=g) * 0.01
    sb = torch.rand(1, n, device="cuda", generator=g) * 0.01
    out = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
    run_gemm_a8w8_bpreshuffle_4wave(a, shuffle_weight(b, layout=(16, 16)), sa, sb, out,
                                    default_4wave_kernel_name(m, n, k))
    ref = (a.float() @ b.float().T) * sa * sb
    return float(10 * torch.log10(ref.pow(2).mean() / (out.float() - ref).pow(2).mean()))


def run():
    f = structure()
    assert f["8w_block_512"] and f["8w_lds_arrays"] == 8 and f["8w_k_loop_unrolled"], f
    assert f["4w_waves"] == 4 and f["4w_grid_2x2"] and f["4w_compiled_k_loop"] and f["4w_mfma_asm_agpr"], f
    points, snrs = [], {}
    for i, (m, n, k) in enumerate(PLACES):
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": n, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        assert case == f"m={m}", case
        acc = kb.accuracy(task, fp8_8wave(), case)["out"]
        assert acc.get("snr_db", 0) >= SNR_MIN_FP8, (m, n, k, acc)
        snrs[f"{m}x{n}x{k} fp8 8w"] = round(acc["snr_db"], 1)
        s = int8_snr(m, n, k)
        assert s >= SNR_MIN_I8, (m, n, k, s)
        snrs[f"{m}x{n}x{k} int8 4w"] = round(s, 1)
        arms = {EIGHT: fp8_8wave(), FOUR: int8_4wave()}
        if i == 1:
            arms[FOUR + " (control copy)"] = int8_4wave()
        times = kb.time_kernels(task, case, arms)
        place = {"op": "gemm_a8w8", "m": m, "n": n, "k": k, "tile": "256x256",
                 "tiles": math.ceil(m / 256) * math.ceil(n / 256), "k_steps_128": k // 128}
        points.append(kb.point(place, times[EIGHT], times[FOUR], labels=(EIGHT, FOUR), claim="a",
                               original=False, line=142))
        if i == 1:
            points.append(kb.point(place, times[FOUR], times[FOUR + " (control copy)"],
                                   labels=(FOUR, FOUR + " (control copy)"), control=True, line=142))
    print(f, snrs)
    return {"points": points, "finding": f"structure {f}; fp8 8-wave vs int8 4-wave race; SNRs {snrs}"}

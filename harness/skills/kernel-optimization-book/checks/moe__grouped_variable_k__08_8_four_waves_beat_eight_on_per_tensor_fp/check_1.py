"""moe/grouped_variable_k.md §8, line 148 (E13): "Tensorwise fp8 grouped, 28 points (4 token counts x 7 shapes): the
4-wave whole loop (256 threads, one wave per SIMD, 256x256 tile, AGPR accumulators) won 28/28 on wgrad (+3-17%), 6/28
on dgrad and 1/28 on the forward NT."

The Turbo grouped fp8 wgrad/dgrad kernels are not on this machine (no grouped variable-K op in AKLR). What can be read
here is the forward-NT half of the relation, 4 waves against 8 waves, on the delivered fp8 NT GEMM (per-token x
per-channel scales, preshuffled B, n 6288, k 7168), whose builder has both: its 4-wave preshuffle kernel (128-row x
128-col tile, B straight to registers, A in LDS) and its 8-wave 256x256 kernel (A and B in LDS). The arms differ in
tile and B path as well as in wave count, so this is a proxy for the forward NT clause, not the wgrad clause.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path
import kbcheck as kb

META = {"order": "moe__grouped_variable_k__08_8_four_waves_beat_eight_on_per_tensor_fp",
        "page": "moe/grouped_variable_k.md", "statements": [148]}
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_a8w8_a_float8_e4m3fn_b_shuffled_n6288_k7168/c8b27d9562fb0f36.json"
M_VALUES = [256, 1024, 1536, 2048, 4096, 8192]
MIN_SNR_DB = 40.0   # every arm read 96 dB or more against the baseline; the delivered kernel itself 100-113 dB


def run():
    mod = kb.load_dir(Path(__file__).resolve().parent / "a8w8")

    def four_wave(*, a, b, a_scale, b_scale, out, **_):
        m, n, k = a.shape[0], b.shape[0], a.shape[1]
        tm, *rest = mod._small_cfg(m)                       # the builder's own 4-wave config for this m
        mod._launch_4w(mod._compile_4w(n, k, tm, 128, 256, *rest), a, b, a_scale, b_scale, out)

    def eight_wave(*, a, b, a_scale, b_scale, out, **_):
        k = a.shape[1]
        mod._launch_8w(mod._compile_8w(k, 2, 8, 256, 8), a, b, a_scale, b_scale, out)   # 256x256, 8 waves

    task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"m": m} for m in M_VALUES]))
    points, acc = [], {}
    for case in task.cases:
        m = int(case.split("=")[1])
        for label, fn in (("4w", four_wave), ("8w", eight_wave), ("delivered", mod.run)):
            acc[f"{case}/{label}"] = got = kb.accuracy(task, fn, case)
            if min(o["snr_db"] for o in got.values()) < MIN_SNR_DB:
                raise RuntimeError(f"{label} wrong at {case}: {got}")
        t = kb.time_kernels(task, case, {"4w": four_wave, "8w": eight_wave, "8w_again": eight_wave})
        place = {"op": "gemm_a8w8", "n": 6288, "k": 7168, "m": m}
        points.append(kb.point(place, t["4w"], t["8w"], line=148, claim="b", original=False,
                               labels=("4-wave preshuffle, 128x128 tile, B to registers",
                                       "8-wave 256x256 tile, A and B in LDS")))
        if m == 4096:
            points.append(kb.point(place, t["8w"], t["8w_again"], line=148, control=True,
                                   labels=("8-wave 256x256", "8-wave 256x256 (same arm)")))
    return {"points": points, "accuracy": acc,
            "finding": "4-wave vs 8-wave fp8 forward NT on the delivered a8w8 GEMM, n 6288 k 7168, m 256-8192"}

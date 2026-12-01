"""gemm/mainloop.md section 2, line 146: "If a third full stage overflows LDS, give one operand a third stage.
(E10) ~11% on a bf16 192x256x64 tile at M=9397, against a ~13% ceiling with the loop-top wait removed; deepening A or
B gained the same. (E11) On 224-352-row bf16 tiles of another kernel either operand's third stage was neutral to 4%
slower: race it."

E10's kernel is delivered (bf16 GEMM n1280 k7168, 67a621bfd7700a60): its builder's DEEP knob gives A or B a third LDS
stage on the 2-stage 192x256x64 tile (2 x 56 KiB; a full third stage, 168 KiB, overflows the 160 KiB LDS). Arms: that
row of its config table with DEEP 0, "a", "b". Axes: m (tiles of 192x256 against 256 CUs: 75, 110, 245, 430);
K and N are fixed by the kernel (7168 = 112 K steps, 1280 = 5 tile columns).
"""
import sys; sys.path.insert(0, "/exp")

import torch

import kbcheck as kb

META = {"order": "gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_", "page": "gemm/mainloop.md",
        "statements": [146]}
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
# the delivered row for 4096 < m <= 12288, DEEP last but one
ROW = (192, 256, 64, 2, 1, 2, 4, False, 8, False, 0, 0, 0, "a", ((0, 0), (0, 1), (1, 1), (1, 2)))


def _arm(mod, m, deep):
    cfg = ROW[:13] + (deep,) + ROW[14:]
    launch, ws_elems = mod._make_launch(m, cfg)

    def run(*, a, b, trans_b, bias, out_dtype, out):
        ws = torch.empty(ws_elems, dtype=torch.float32, device=a.device) if ws_elems else out
        launch(a, b, out, ws)
    return run


def run():
    mod = kb.load_impl(IMPL)
    points = []
    for m in (9397, 2732, 4096, 16384):
        task = kb.Task(kb.schema_text(IMPL, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {"two": _arm(mod, m, 0), "deep_a": _arm(mod, m, "a"), "deep_b": _arm(mod, m, "b")}
        for label, r in arms.items():
            acc = kb.accuracy(task, r, case)["out"]
            # the delivered kernel's own SNR against the baseline is ~50 dB here; hold every arm to 40
            assert acc["snr_db"] > 40, (m, label, acc)
        if m == 9397:
            arms["two_again"] = arms["two"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 1280, "k": 7168, "m": m, "dtype": "bf16", "tile": "192x256x64",
                 "tiles": -(-m // 192) * 5, "k_steps": 112}
        two = "A 2 / B 2 LDS stages (192x256x64)"
        points.append(kb.point(place, t["deep_a"], t["two"], line=146, claim="a", original=m == 9397,
                               labels=("A 3 / B 2 LDS stages (192x256x64)", two)))
        points.append(kb.point(place, t["deep_b"], t["two"], line=146, claim="a", original=m == 9397,
                               labels=("A 2 / B 3 LDS stages (192x256x64)", two)))
        points.append(kb.point(place, t["deep_a"], t["deep_b"], line=146, claim="tie", original=m == 9397,
                               labels=("A 3 / B 2 LDS stages (192x256x64)", "A 2 / B 3 LDS stages (192x256x64)")))
        if "two_again" in t:
            points.append(kb.point(place, t["two"], t["two_again"], line=146, control=True,
                                   labels=(two, two + ", same arm again")))
    return {"points": points, "finding": "one operand's third LDS stage against two stages on E10's delivered "
                                         "bf16 kernel, across m"}

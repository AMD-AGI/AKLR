"""gemm/mainloop.md section 2, line 146, along K: "If a third full stage overflows LDS, give one operand a third stage.
(E10) ~11% on a bf16 192x256x64 tile at M=9397 ... (E33) At K=512 (8 K-blocks per tile) on bf16 GEMMs ... read
faster ... but a separate in-process run read both slower ... race it rather than rule it out."

check_3 measures E10's kernel (bf16 n1280, k7168, 112 K-blocks) along m. This check moves K, the axis E33 says changes
the answer: the same builder (n1280/kernel.py, the delivered source with only a PRIO switch, left at the delivered
"first") built with K_DIM = 512, 1024, 2048 (8, 16, 32 K-blocks of 64), same 192x256x64 2-stage row with DEEP 0 / a / b.
"""
import sys; sys.path.insert(0, "/exp")
from pathlib import Path

import torch

import kbcheck as kb

META = {"order": "gemm__mainloop__03_2_the_8_wave_pipeline_fp8_compile_dense_", "page": "gemm/mainloop.md",
        "statements": [146]}
IMPL = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1280_k7168/67a621bfd7700a60.json"
HERE = Path(__file__).resolve().parent
ROW = (192, 256, 64, 2, 1, 2, 4, False, 8, False, 0, 0, 0, "a", ((0, 0), (0, 1), (1, 1), (1, 2)))


def _arm(k, m, deep):
    mod = kb.load_dir(HERE / "n1280")
    mod.K_DIM = k
    launch, ws_elems = mod._make_launch(m, ROW[:13] + (deep,) + ROW[14:])

    def run(*, a, b, trans_b, bias, out_dtype, out):
        ws = torch.empty(ws_elems, dtype=torch.float32, device=a.device) if ws_elems else out
        launch(a, b, out, ws)
    return run


def run():
    points = []
    for k, m in ((512, 9397), (1024, 9397), (2048, 9397), (512, 2732)):
        task = kb.Task(kb.schema_text(IMPL, axes={"n": 1280, "k": k}, workloads=[{"m": m}]))
        case = task.cases[0]
        arms = {"two": _arm(k, m, 0), "deep_a": _arm(k, m, "a"), "deep_b": _arm(k, m, "b")}
        for label, r in arms.items():
            acc = kb.accuracy(task, r, case)["out"]
            assert acc["snr_db"] > 40, (k, m, label, acc)
        if (k, m) == (512, 9397):
            arms["two_again"] = arms["two"]
        t = kb.time_kernels(task, case, arms)
        place = {"op": "gemm", "n": 1280, "k": k, "m": m, "dtype": "bf16", "tile": "192x256x64",
                 "tiles": -(-m // 192) * 5, "k_steps": k // 64}
        two = "A 2 / B 2 LDS stages (192x256x64)"
        points.append(kb.point(place, t["deep_a"], t["two"], line=146, claim="a",
                               labels=("A 3 / B 2 LDS stages (192x256x64)", two)))
        points.append(kb.point(place, t["deep_b"], t["two"], line=146, claim="a",
                               labels=("A 2 / B 3 LDS stages (192x256x64)", two)))
        points.append(kb.point(place, t["deep_a"], t["deep_b"], line=146, claim="tie",
                               labels=("A 3 / B 2 LDS stages (192x256x64)", "A 2 / B 3 LDS stages (192x256x64)")))
        if "two_again" in t:
            points.append(kb.point(place, t["two"], t["two_again"], line=146, control=True,
                                   labels=(two, two + ", same arm again")))
    return {"points": points, "finding": "one operand's third LDS stage against two stages on E10's builder at short K"}

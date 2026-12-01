"""attention/mfma_layout.md, section "8. fp8 MFMAs", line 189 (evidence E21):

  "Converting e4m3 to bf16 for a bf16 MFMA: `v_cvt_scalef32_pk_bf16_fp8` with scale 1.0 is one bit-exact
  instruction per pair, half the VALU of `v_cvt_pk_f32_fp8` plus `v_cvt_pk_bf16_f32`."

Measured on cvt_probe.hip (HIP builtins, hipcc for gfx950; E21 used FlyDSL 0.3.2 on the same instructions):
  - bit-exactness: all 256 e4m3 codes converted on the GPU by both paths, compared bitwise with torch's
    float8_e4m3fn -> bfloat16 (the two NaN codes compared as NaN);
  - instruction count: the VALU conversion instructions hipcc emits for one 32-bit word (4 codes);
  - time: a VALU-bound loop that converts 16 codes per lane per iteration and folds the results with an add and an
    xor (the same 16 non-conversion VALU ops in both arms), on kbcheck's graph timer, at three grid sizes.
"""
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, "/exp")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kbcheck as kb
import torch

from hipmod import Module

META = {"order": "attention__mfma_layout__08_8_fp8_mfmas", "page": "attention/mfma_layout.md", "statements": [189]}
HERE = Path(__file__).resolve().parent
TEMPLATE = "/exp/aklr/aklr/plugins/aiter/provider/gemm/impls/flydsl/gemm_n1024_k7168/339a1e8f35d37e20.json"


def valu_counts(asm: str, kernel: str, loop_only: bool) -> dict:
    body = asm.split(f"\n{kernel}:", 1)[1].split("s_endpgm", 1)[0]
    if loop_only:
        body = body.split("Loop Header", 1)[1].split("s_cbranch", 1)[0]
    counts = {}
    for name in re.findall(r"^\s+(v_[a-z0-9_]+)", body, re.M):
        counts[name] = counts.get(name, 0) + 1
    return counts


def run():
    module = Module(HERE / "cvt_probe.hip")
    asm_file = HERE / "build" / "cvt_probe.s"
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O3", "-S", "--cuda-device-only", str(HERE / "cvt_probe.hip"),
                    "-o", str(asm_file)], check=True, capture_output=True)
    asm = asm_file.read_text()
    points = []
    # instruction count for one word (4 codes = 2 pairs)
    one = valu_counts(asm, "convert_one", False)
    two = valu_counts(asm, "convert_two", False)
    n_one = sum(v for k, v in one.items() if "cvt" in k)
    n_two = sum(v for k, v in two.items() if "cvt" in k)
    place = {"op": "e4m3_to_bf16", "codes": 4, "compiler": "hipcc gfx950 -O3"}
    points.append(kb.value(place, [n_one], what="conversion VALU instructions, v_cvt_scalef32_pk_bf16_fp8 path",
                           claimed=2, unit="instructions", line=189, original=True))
    points.append(kb.value(place, [n_two], what="conversion VALU instructions, v_cvt_pk_f32_fp8 + v_cvt_pk_bf16_f32 path",
                           claimed=4, unit="instructions", line=189, original=True))
    # bit-exactness on every code
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    words = codes.view(torch.int32).cuda()  # 64 words
    reference = codes.view(torch.float8_e4m3fn).to(torch.bfloat16).view(torch.int16).cuda()
    nan = torch.isnan(codes.view(torch.float8_e4m3fn).float()).cuda()
    for name in ("convert_one", "convert_two"):
        out = torch.zeros(128, dtype=torch.int32, device="cuda")
        with kb.card():
            module.launcher(name, 1, 64, words, out, 64)()
            torch.cuda.synchronize()
        got = out.view(torch.int16)
        got_nan = torch.isnan(got.view(torch.bfloat16).float())
        mismatches = int(((got != reference) & ~nan).sum().item()) + int((nan != got_nan).sum().item())
        points.append(kb.value({**place, "codes": 256}, [mismatches], what=f"codes not bit-equal to torch, {name}",
                               claimed=None, unit="codes", line=189, original=True))
    # time in a VALU-bound loop
    src = torch.randint(0, 2 ** 31 - 1, (256,), dtype=torch.int32, device="cuda") & 0x77777777
    sink = torch.zeros(4, dtype=torch.int32, device="cuda")
    task = kb.Task(kb.schema_text(TEMPLATE, axes={"n": 1024, "k": 7168}, workloads=[{"m": 1}]))
    loop_one, loop_two = valu_counts(asm, "loop_one", True), valu_counts(asm, "loop_two", True)
    points.append(kb.value({"op": "e4m3_to_bf16", "codes": 16, "loop": "cvt + add + xor"},
                           [sum(loop_two.values()) / sum(loop_one.values())],
                           what="VALU per loop iteration, two-step over one-step", unit="x", line=189))
    for blocks, iters in ((4096, 2000), (256, 8000), (8, 8000)):
        place = {"op": "e4m3_to_bf16", "loop": "16 codes per lane per iteration, cvt + add + xor",
                 "waves_launched_per_simd": blocks * 4 // 1024 or 1, "busy_cus": min(256, blocks)}
        arms = {"one": module.launcher("loop_one", blocks, 256, src, sink, iters),
                "two": module.launcher("loop_two", blocks, 256, src, sink, iters)}
        if blocks == 256:
            arms["one copy"] = arms["one"]
        times = kb.time_arms(task, arms, rounds=16)
        points.append(kb.point(place, times["one"], times["two"],
                               labels=("v_cvt_scalef32_pk_bf16_fp8 (1 per pair)",
                                       "v_cvt_pk_f32_fp8 + v_cvt_pk_bf16_f32 (2 per pair)"),
                               claim="a", line=189))
        if blocks == 256:
            points.append(kb.point(place, times["one"], times["one copy"],
                                   labels=("v_cvt_scalef32_pk_bf16_fp8 (1 per pair)", "same, copy"),
                                   control=True, line=189))
    return {"points": points,
            "finding": f"one-step path {one} vs two-step {two} per word; see bit-exact counts and loop times"}

"""flydsl/attention.md, section "mfma_layout §8 fp8 MFMAs", line 137 (unmarked, no evidence id):

  "e4m3 → bf16 for a bf16 MFMA: `rocdl.cvt_scalef32_pk_bf16_fp8(T.vec(2, T.bf16), word, one, hi)`, the generated
  MLIR builder: `word` (an i32 holding four e4m3) and `one` (f32 1.0) must be MLIR values, e.g.
  `fx.Float32(1.0).ir_value()`; a Python float or a FlyDSL number raises. `hi` is a Python bool, whether the low or
  the high pair is converted; scale 1.0 gives the card's bit-exact conversion."

Probe (cvt_probe.py): a FlyDSL kernel, thread i converts word i of the 256 e4m3 codes, lo pair (hi=False) and
hi pair (hi=True), packed bf16 read back and compared bitwise with torch float8_e4m3fn -> bfloat16.
  - which operand forms build and which raise (scale: ir_value / fx.Float32 / Python float; word: ir_value / fx.Int32);
  - mismatches on the 254 non-NaN codes and on the 2 NaN codes, scale 1.0;
  - scale 2.0, 0.5, 4.0: whether the result is x*scale or x/scale;
  - final ISA (FLYDSL_DUMP_IR=1 in a subprocess): the instructions emitted and the op_sel of the hi form.
No timing: the statement states no speed relation.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kbcheck as kb
import torch

META = {"order": "flydsl__attention__07_mfma_layout_8_fp8_mfmas", "page": "flydsl/attention.md", "statements": [137]}
PLACE = {"op": "e4m3_to_bf16", "intrinsic": "rocdl.cvt_scalef32_pk_bf16_fp8", "toolchain": "FlyDSL 0.3.2"}


def run():
    import cvt_probe
    points = []
    codes = torch.arange(256, dtype=torch.int32).to(torch.uint8)
    ref = codes.view(torch.float8_e4m3fn).to(torch.bfloat16)
    nan = torch.isnan(ref.float())
    with kb.card():
        words = codes.view(torch.int32).cuda()
        # operand forms
        forms = {}
        for sf, wf in (("ir_value", "ir_value"), ("python", "ir_value"), ("fx", "ir_value"), ("ir_value", "fx")):
            try:
                cvt_probe.convert(cvt_probe.build(scale_form=sf, word_form=wf), words)
                forms[(sf, wf)] = "builds"
            except Exception as e:  # noqa: BLE001
                forms[(sf, wf)] = f"raises {type(e).__name__}"
            points.append(kb.value({**PLACE, "scale_operand": sf, "word_operand": wf},
                                   [0.0 if forms[(sf, wf)] == "builds" else 1.0],
                                   what=f"raises at trace (1) or builds (0): {forms[(sf, wf)]}",
                                   unit="flag", line=137, original=True))
        # bit-exactness at scale 1.0
        got = cvt_probe.convert(cvt_probe.build(), words).view(torch.int16).cpu()
        r16 = ref.view(torch.int16)
        finite_bad = int(((got != r16) & ~nan).sum())
        nan_bad = int(((got != r16) & nan).sum())
        nan_bits = sorted({hex(x & 0xFFFF) for x in got[nan].tolist()})
        got_nan = torch.isnan(got.view(torch.bfloat16).float())
        points.append(kb.value({**PLACE, "scale": 1.0, "codes": "254 non-NaN"}, [finite_bad],
                               what="codes not bit-equal to torch", unit="codes", line=137, original=True))
        points.append(kb.value({**PLACE, "scale": 1.0, "codes": "2 NaN (0x7F, 0xFF)"}, [nan_bad],
                               what=f"NaN codes whose bf16 bits differ from torch's 0x7fc0 (GPU wrote {nan_bits})",
                               unit="codes", line=137))
        points.append(kb.value({**PLACE, "scale": 1.0, "codes": "2 NaN (0x7F, 0xFF)"},
                               [int((got_nan != nan).sum())], what="codes whose NaN-ness differs from torch",
                               unit="codes", line=137))
        # what the scale does
        scale_rule = {}
        for sc in (2.0, 0.5, 4.0):
            g = cvt_probe.convert(cvt_probe.build(scale=sc), words).view(torch.bfloat16).cpu().float()
            mul = int((g[~nan] != ref.float()[~nan] * sc).sum())
            div = int((g[~nan] != ref.float()[~nan] / sc).sum())
            scale_rule[sc] = (mul, div)
            points.append(kb.value({**PLACE, "scale": sc, "codes": "254 non-NaN"}, [mul],
                                   what="codes not equal to x * scale", unit="codes", line=137))
            points.append(kb.value({**PLACE, "scale": sc, "codes": "254 non-NaN"}, [div],
                                   what="codes not equal to x / scale", unit="codes", line=137))
    # ISA
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d, KBCHECK_NO_TRACER="1")
        with kb.card():
            subprocess.run([sys.executable, str(HERE / "isa_dump.py")], env=env, check=True, capture_output=True)
        isa = "".join(p.read_text() for p in Path(d).rglob("*final_isa.s"))
    cvts = re.findall(r"^\s+(v_cvt\w*)([^\n]*)", isa, re.M)
    n = sum(1 for name, _ in cvts if name == "v_cvt_scalef32_pk_bf16_fp8")
    n_hi = sum(1 for name, rest in cvts if name == "v_cvt_scalef32_pk_bf16_fp8" and "op_sel:[1,0,0]" in rest)
    other = sorted({name for name, _ in cvts if name != "v_cvt_scalef32_pk_bf16_fp8"})
    points.append(kb.value({**PLACE, "scale": 1.0, "isa": "2 calls (hi=False, hi=True)"}, [n],
                           what="v_cvt_scalef32_pk_bf16_fp8 emitted", claimed=2, unit="instructions", line=137))
    points.append(kb.value({**PLACE, "scale": 1.0, "isa": "2 calls (hi=False, hi=True)"}, [n_hi],
                           what="of them with op_sel:[1,0,0] (the hi=True call)", claimed=1, unit="instructions",
                           line=137))
    points.append(kb.value({**PLACE, "scale": 1.0, "isa": "2 calls (hi=False, hi=True)"}, [len(other)],
                           what=f"other v_cvt instructions emitted: {other}", unit="kinds", line=137))
    return {"points": points,
            "finding": (f"operand forms {forms}; scale 1.0: {finite_bad} of 254 non-NaN codes differ from torch, "
                        f"NaN codes written as {nan_bits} ({nan_bad} of 2 differ in bits from torch's 0x7fc0); "
                        f"scale (mul, div mismatches) {scale_rule}; ISA {n} v_cvt_scalef32_pk_bf16_fp8, "
                        f"{n_hi} with op_sel:[1,0,0], other cvts {other}")}

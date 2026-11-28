"""hardware/gfx950/matrix_core.md, section "Scaled MFMA (ch07 §7.2, §7.2.1, §7.1.5 rules)", line 149 (no evidence id):

  - **Enable.** "ABID[0] = 1'b1 : Must be set for V_MFMA_SCALE_…"; "ABID[0] = 1'b0 : forces all scales into the
    ALU as 1.0f" (§7.1.5 rules). "The scale value is used just for one instruction and does not carry forward into
    non-"scale" MFMA ops" (§7.2.1).

A manual quote, so no timing decides it; this check runs it on the hardware instead. One wave issues hand-encoded
v_mfma_f32_16x16x128_f8f6f4 (FP8 E4M3 A and B, random data) in five forms (scaled_mfma_abid.hip):
  plain                 no v_mfma_ld_scale prefix, ABID[0]=0 (the reference)
  scaled_abid1          prefix + ABID[0]=1, what LLVM emits for __builtin_amdgcn_mfma_scale_*
  scaled_abid0          prefix + ABID[0]=0
  plain_after_scaled    a scaled one (ABID1), then a plain one into a zeroed accumulator; the plain result is read
  plain_abid1_noprefix  ABID[0]=1 with no prefix (outside what the manual allows; read for the record)
Scales are uniform over all lanes (E8M0 bytes sa, sb), so the expected ratio to plain is 2^(sa+sb-254) and no lane
map is involved. Readings are ratios per output element (256 per trial, 4 data seeds), not times.
"""
import ctypes
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "/exp")
import kbcheck as kb  # noqa: E402

META = {"order": "hardware__gfx950__matrix_core__06_scaled_mfma_ch07_7_2_7_2_1_7_1_5_rules",
        "page": "hardware/gfx950/matrix_core.md", "statements": [149]}
HERE = Path(__file__).resolve().parent
MODES = ["plain", "scaled_abid1", "scaled_abid0", "plain_after_scaled", "plain_abid1_noprefix"]
OP = "v_mfma_f32_16x16x128_f8f6f4"


def build():
    out = Path(tempfile.mkdtemp(prefix="kbcheck_smfma_")) / "lib.so"
    subprocess.run(["hipcc", "--offload-arch=gfx950", "-O2", "-shared", "-fPIC",
                    str(HERE / "scaled_mfma_abid.hip"), "-o", str(out)], check=True)
    lib = ctypes.CDLL(str(out))
    lib.launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    return lib


def run():
    import torch
    lib = build()
    points = []
    for sa, sb in ((129, 128), (120, 125), (127, 127)):
        ratios = {m: [] for m in MODES}
        diffs_after = []
        for seed in range(4):
            g = torch.Generator().manual_seed(seed)
            a = torch.randn(64 * 32, generator=g).to(torch.float8_e4m3fn).view(torch.int8).view(torch.int32).cuda()
            b = torch.randn(64 * 32, generator=g).to(torch.float8_e4m3fn).view(torch.int8).view(torch.int32).cuda()
            out = torch.full((5, 64, 4), float("nan"), device="cuda")
            rc = lib.launch(a.data_ptr(), b.data_ptr(), out.data_ptr(), sa, sb)
            assert rc == 0, f"hip error {rc}"
            out = out.cpu().reshape(5, -1).double()
            plain = out[0]
            keep = plain.abs() > 1e-3
            for i, m in enumerate(MODES):
                ratios[m] += (out[i][keep] / plain[keep]).tolist()
            diffs_after += (out[3] - plain).abs().tolist()
        expect = 2.0 ** (sa + sb - 254)
        for m, claimed in (("scaled_abid1", expect), ("scaled_abid0", 1.0), ("plain_after_scaled", 1.0),
                           ("plain_abid1_noprefix", None)):
            points.append(kb.value({"op": OP, "fmt": "e4m3", "form": m, "scale_a": sa, "scale_b": sb},
                                   ratios[m], what=f"{m} / plain, per element", claimed=claimed, unit="x",
                                   tolerance_pct=0.001, line=149, original=(m != "plain_abid1_noprefix")))
        points.append(kb.value({"op": OP, "fmt": "e4m3", "form": "plain_after_scaled_absdiff",
                                "scale_a": sa, "scale_b": sb}, diffs_after,
                               what="max-type |plain after scaled - plain|", unit="abs", line=149))
    return {"points": points, "finding": "see verdict lines: scaled/plain ratio per form against 2^(sa+sb-254)"}

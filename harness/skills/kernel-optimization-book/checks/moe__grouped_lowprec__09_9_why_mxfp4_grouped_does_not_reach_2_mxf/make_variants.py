"""Writes w4/kernel.py (the delivered MiniMax-M2 MXFP4 MoE, unchanged but for a WAVES knob = 4) and w8/kernel.py
(the same 64 x BN tiles of both MXFP4 expert GEMMs split over 8 waves: warps_per_cta [2, 4], so a wave owns half
the rows it owned at 4 waves and issues half the MFMAs per K step; every layout of the expert GEMM path at 8 warps,
launched with num_warps=8)."""
import json, re, sys
from pathlib import Path
SRC = "/exp/aklr/aklr/plugins/sglang/models/minimax_m2/impls/triton/minimax_m2_mxfp4_moe_shuffled_16x16_model_dim3072_n_routed256_n_experts64_inter_dim1536/d91394202d606f1c.json"
here = Path(__file__).resolve().parent
text = json.load(open(SRC))["kernel"]["sources"][0]["content"]

def section(t, start, end):
    i = t.index(start); j = t.index(end, i + len(start))
    return i, j

def patch(waves):
    t = text
    i, j = section(t, "def _store_swiglu_quantized(", "def _grouped_tile(")
    body = t[i:j]
    body = body.replace("[4, 1]", "[WAVES, 1]").replace("warps_per_cta=[1, 4]", "warps_per_cta=[WAVES // 4, 4]")
    body = body.replace("gl.BlockedLayout([4], [64], [4], [0])", "gl.BlockedLayout([4], [64], [WAVES], [0])")
    t = t[:i] + body + t[j:]
    # the launches of _expert_gemm_3
    t = re.sub(r"(_expert_gemm_3\[[^\n]*\]\()", r"\1", t)
    for name in ("first.block_k,", "down_config.block_k,"):
        t = t.replace("        " + name + "\n    )", "        " + name + "\n        num_warps=WAVES,\n    )")
    assert t.count("num_warps=WAVES") == 2, t.count("num_warps=WAVES")
    t = t.replace("from triton.experimental.gluon import language as gl\n",
                  "from triton.experimental.gluon import language as gl\n\nWAVES = gl.constexpr(%d)\n" % waves, 1)
    return t

for w in (4, 8):
    (here / f"w{w}").mkdir(exist_ok=True)
    (here / f"w{w}" / "kernel.py").write_text(patch(w))
print("ok")

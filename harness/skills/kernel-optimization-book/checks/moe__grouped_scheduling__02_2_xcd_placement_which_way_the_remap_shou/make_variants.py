"""Writes the arms of check_1 from the delivered MXFP4 fused MoE (model_dim 4096, 32 of 257 experts, inter 4096):
variants/x<S>g<G>/kernel.py, where S is the XCD slicing of the tile order (8: `_chiplet_order`, the delivered
contiguous slices; 1: identity, the hardware round-robin) and G the GROUP_M of the large-M path (delivered: 4)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = ("/exp/aklr/aklr/plugins/aiter/provider/fused_moe/impls/flydsl/fused_moe_has_expert_mask_shuffled_16x16_model_dim4096_"
       "n_experts32_topk2_inter_dim4096_global_experts257/f177ca7a63aba628.json")

ORDER = """def _chiplet_order(pid, bound):
    chiplet = pid % 8
"""
CONFIG = "GROUP_M=4, BN2=128, KSTEP2=2, ROW_MAJOR2=True, SPLIT2=2, ZERO1=M >= 16384)"


def make(slices, group_m):
    text = json.loads(Path(SRC).read_text())["kernel"]["sources"][0]["content"]
    assert text.count(ORDER) == 1 and text.count(CONFIG) == 1
    if slices == 1:
        text = text.replace(ORDER, "def _chiplet_order(pid, bound):\n    return pid\n\n\ndef _chiplet_order_8(pid, bound):\n    chiplet = pid % 8\n")
    text = text.replace(CONFIG, CONFIG.replace("GROUP_M=4", f"GROUP_M={group_m}"))
    out = HERE / "variants" / f"x{slices}g{group_m}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.py").write_text(text)


if __name__ == "__main__":
    for s in (1, 8):
        for g in (1, 2, 4):
            make(s, g)

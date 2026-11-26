"""attention/mfma_layout.md section 6, line 154 (E13), its instruction and register part: "Per iteration `v_add_f32`
68 -> 0 and `permlane32_swap` 2 -> 0 for 8 new 16x16x32 MFMAs; VGPR 162 -> 150", and line 156: "These MFMAs anchor
register allocation: removing or replacing them raised spills sharply".
Counted in the final ISA (FlyDSL's dump, fresh cache, isa_counts.py beside this file) of the two arms of check_1: the
delivered short_attn.py of mla_prefill_varlen (VALU row sum) and rowsum_mfma/ (MFMA row sum), at n_q 893 and 4096
(one build per 64-row block count). Whole-kernel static counts: the kernel has two step bodies (the diagonal step and
the loop step). Not a timing.
"""
import sys; sys.path.insert(0, "/exp")
import os
import tempfile
import kbcheck as kb

META = {"order": "attention__mfma_layout__06_6_row_sums_on_the_matrix_pipe", "page": "attention/mfma_layout.md",
        "statements": [154, 156]}
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def run():
    import isa_counts
    points = []
    delivered = str(kb.unpack_impl(isa_counts.DELIVERED, tempfile.mkdtemp(prefix="deliv_")))
    arms = {"VALU adds + end permlane reduce (delivered short_attn)": delivered + "/short_attn.py",
            "16x16x32 MFMA all-ones row sum": os.path.join(HERE, "rowsum_mfma", "short_attn.py")}
    for n in (893, 4096):
        for label, src in arms.items():
            c = isa_counts.count(src, n)
            place = {"op": "mla_prefill_varlen", "n_q": n, "n_heads": 12, "qk_head_dim": 192, "v_head_dim": 128,
                     "causal": True, "arm": label}
            for what, val in (("v_add_f32 in the kernel", c["v_add_f32"]),
                              ("v_pk_add_f32 in the kernel", c["v_pk_add_f32"]),
                              ("v_permlane*_swap in the kernel", c["permlane_swap"]),
                              ("v_mfma in the kernel", c["mfma"]),
                              (".vgpr_count", int(c["vgpr_count"][0])),
                              (".vgpr_spill_count", int(c["spill"][0]))):
                points.append(kb.value(place, [float(val)], what=what, unit="count", line=154))
    return {"points": points, "finding": "static ISA counts of the VALU and MFMA row-sum arms of check_1"}

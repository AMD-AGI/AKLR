"""attention/mfma_layout.md section 6, "Row sums on the matrix pipe":

line 154: "*(field, E13)* Per iteration `v_add_f32` 68 -> 0 and `permlane32_swap` 2 -> 0 for 8 new 16x16x32 MFMAs; VGPR
162 -> 150; +1.96%; SNR 51.26 -> 51.61 dB because numerator and denominator share the bf16 P."
line 156: "These MFMAs anchor register allocation ... *(field, E14)* Restoring an MFMA row sum in a different online
forward was within noise; price it per kernel."

E13's kernel (Primus-Turbo hd64 forward, Sq=Skv=16384) is not on this machine. The relation is measured on the one
FlyDSL bf16 online-softmax forward delivered here: mla_prefill_varlen's short-sequence kernel (short_attn.py, causal,
qk 192 / v 128, 16x16x32 QK and P.V, a lane holds one q row, P as B of O^T = V^T P^T), which sums each step's P with
VALU adds and reduces the four lane groups with permlane16/32 swaps once at the end of the walk. The other arm,
rowsum_mfma/, is the same file with the row sum as one v_mfma_f32_16x16x32_bf16 per step, all-ones A over the same
bf16 P (in this layout D already holds the row's sum in every lane, so the end reduction goes too).
Axes: n_q (keys walked per row block, 64-row blocks x 12 heads = workgroups against 256 CUs: n_q 128 -> 24 WGs,
1024 -> 192 WGs + cut halves) and n_heads (48 heads: 768 WGs at n_q 1024, three rounds of the CUs).
The short path serves n_q <= 1024 (the delivered kernel.py routes longer sequences to aiter's assembly); n_q 4096 and
16384 (E13's length) run the same short_attn.py with that routing off in both arms (valu_long/, rowsum_mfma/).
Also: SNR of each arm against an fp32 reference on the same inputs (line 154's SNR part).
"""
import sys; sys.path.insert(0, "/exp")
import os
import kbcheck as kb

META = {"order": "attention__mfma_layout__06_6_row_sums_on_the_matrix_pipe", "page": "attention/mfma_layout.md",
        "statements": [154, 156]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
            "mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json")
VALU = "VALU adds + end permlane reduce (delivered short_attn)"
MFMA = "16x16x32 MFMA all-ones row sum"
PLACES = [(12, 128), (12, 256), (12, 512), (12, 893), (12, 1024), (48, 512), (48, 1024), (12, 4096), (12, 16384)]
ORIGINAL = (12, 893)  # the delivered workload served by this kernel


def snr_vs_fp32(task, run, case):
    import torch
    call = task.kernel_call(case)
    run(**call)
    torch.cuda.synchronize()
    q, k, v, out = call["q"].float(), call["k"].float(), call["v"].float(), call["output"].float()
    n = q.shape[0]
    s = torch.einsum("qhd,khd->hqk", q, k) * float(call["sm_scale"])
    s = s.masked_fill(torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), 1), float("-inf"))
    ref = torch.einsum("hqk,khd->qhd", s.softmax(-1), v)
    err = (out - ref).pow(2).sum().item()
    return 10 * __import__("math").log10(ref.pow(2).sum().item() / err)


def run():
    points = []
    valu = kb.load_impl(TEMPLATE)
    mfma = kb.load_dir(os.path.join(HERE, "rowsum_mfma"))
    # past 1024 rows the delivered kernel.py routes to aiter's assembly: valu_long/ is the delivered files with that
    # routing off (the same short_attn.py at every length), as rowsum_mfma/kernel.py
    valu_long = kb.load_dir(os.path.join(HERE, "valu_long"))
    for heads, n in PLACES:
        task = kb.Task(kb.schema_text(TEMPLATE, axes={"n_heads": heads},
                                      workloads=[{"n_q": n, "n_kv": n, "n_offsets": 2}]))
        case = task.cases[0]
        acc = {}
        base = valu if n <= 1024 else valu_long
        for label, k in ((VALU, base), (MFMA, mfma)):
            acc[label] = kb.accuracy(task, k.run, case)["output"]["snr_db"]
        # held to the delivered kernel's own SNR against the (fp8) baseline at this case, within 0.1 dB
        assert acc[MFMA] > acc[VALU] - 0.1, (case, acc)
        place = {"op": "mla_prefill_varlen", "n_q": n, "n_kv": n, "n_heads": heads, "qk_head_dim": 192,
                 "v_head_dim": 128, "causal": True, "kernel": "short_attn 64-row WG, 16x16x32"}
        original = (heads, n) == ORIGINAL
        arms = {VALU: base.run, MFMA: mfma.run}
        if original:
            arms["VALU (control copy)"] = valu.run
        t = kb.time_kernels(task, case, arms)
        points.append(kb.point(place, t[MFMA], t[VALU], labels=(MFMA, VALU), claim="a", original=original,
                               line=154))
        if original:
            points.append(kb.point(place, t[VALU], t["VALU (control copy)"], labels=(VALU, "VALU (control copy)"),
                                   control=True, line=154))
            for label, k in ((VALU, valu), (MFMA, mfma)):
                points.append(kb.value(dict(place, arm=label), [snr_vs_fp32(task, k.run, case)],
                                       what="SNR dB against an fp32 reference (same bf16 inputs)",
                                       unit="dB", line=154))
    return {"points": points,
            "finding": "MFMA row sum against VALU adds + end permlane reduce in a delivered FlyDSL online-softmax "
                       "forward (qk192/v128), n_q 128..1024, 12 and 48 heads"}

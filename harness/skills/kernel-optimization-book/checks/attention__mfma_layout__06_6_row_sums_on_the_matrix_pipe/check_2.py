"""attention/mfma_layout.md section 6, line 159: "An MFMA that reads P straight from an inline-asm pack needs padding
the compiler cannot add (`schedule_sync.md`). *(field, E15)* Symptom: non-deterministic results with errors on half of
the q rows."  E15: Primus-Turbo hd64 forward (not on this machine): SNR 25 dB, det=False, bad rows (q//4)%2==0.

Measured here on the delivered FlyDSL forward of mla_prefill_varlen (short_attn.py, qk192/v128, causal) with the MFMA
row sum of check_1: arm rowsum_mfma/ packs P with the compiler's conversion; arm rowsum_mfma_asmpack/ packs it with
inline-asm v_cvt_pk_bf16_f32 (has_side_effects, as the delivered fused_moe kernels write it) read straight by the
row-sum MFMA and the P.V MFMAs, with no padding added. For each arm: SNR against an fp32 reference, whether 8 calls
on the same inputs give bit-identical outputs, and the error of rows (q//4)%2==0 over the other rows. Not a timing.
A third arm, rowsum_mfma_asmpack_nop/, adds E15's fix (sched_barrier(0) + s_nop 1 after the pack).
"""
import sys; sys.path.insert(0, "/exp")
import math
import os
import kbcheck as kb

META = {"order": "attention__mfma_layout__06_6_row_sums_on_the_matrix_pipe", "page": "attention/mfma_layout.md",
        "statements": [159]}
HERE = os.path.dirname(os.path.abspath(__file__))
TEMPLATE = ("/exp/aklr/aklr/plugins/aiter/provider/mla_prefill/impls/flydsl/"
            "mla_prefill_varlen_n_heads12_qk_head_dim192_v_head_dim128/f11f028bedd82c4a.json")
ARMS = {"MFMA row sum, compiler bf16 pack": "rowsum_mfma",
        "MFMA row sum, inline-asm v_cvt_pk_bf16_f32 pack, no padding": "rowsum_mfma_asmpack",
        "MFMA row sum, inline-asm pack + sched_barrier(0) + s_nop 1": "rowsum_mfma_asmpack_nop"}
REPEATS = 8


def run():
    import torch
    points = []
    for n in (893, 4096):
        task = kb.Task(kb.schema_text(TEMPLATE, workloads=[{"n_q": n, "n_kv": n, "n_offsets": 2}]))
        case = task.cases[0]
        call = task.kernel_call(case)
        q, k, v = call["q"].float(), call["k"].float(), call["v"].float()
        ref = torch.empty(n, q.shape[1], v.shape[2], device=q.device)
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool, device=q.device), 1)
        for h in range(q.shape[1]):
            s = (q[:, h] @ k[:, h].T) * float(call["sm_scale"])
            ref[:, h] = s.masked_fill(mask, float("-inf")).softmax(-1) @ v[:, h]
        rows = torch.arange(n, device=q.device)
        bad_rows = ((rows // 4) % 2) == 0
        for label, folder in ARMS.items():
            kernel = kb.load_dir(os.path.join(HERE, folder))
            outs = []
            for _ in range(REPEATS):
                call["output"].fill_(float("nan"))
                kernel.run(**call)
                torch.cuda.synchronize()
                outs.append(call["output"].clone())
            identical = all(torch.equal(outs[0], o) for o in outs[1:])
            snrs, ratios = [], []
            for o in outs:
                err = (o.float() - ref).pow(2)
                snrs.append(10 * math.log10(ref.pow(2).sum().item() / max(err.sum().item(), 1e-30)))
                per_row = err.sum(dim=(1, 2))
                ratios.append(per_row[bad_rows].mean().item() / max(per_row[~bad_rows].mean().item(), 1e-30))
            place = {"op": "mla_prefill_varlen", "n_q": n, "n_kv": n, "n_heads": 12, "qk_head_dim": 192,
                     "v_head_dim": 128, "causal": True, "arm": label}
            points.append(kb.value(place, snrs, what="SNR dB against an fp32 reference, 8 calls", unit="dB",
                                   line=159))
            points.append(kb.value(place, [1.0 if identical else 0.0], what="8 calls bit-identical (1 yes, 0 no)",
                                   unit="bool", line=159))
            points.append(kb.value(place, ratios, what="mean squared error of rows (q//4)%2==0 over the other rows",
                                   unit="ratio", line=159))
    return {"points": points, "finding": "inline-asm bf16 pack of P read straight by the row-sum and P.V MFMAs, "
                                         "against the compiler's pack: SNR, determinism, row pattern"}

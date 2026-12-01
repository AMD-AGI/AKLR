"""attention/mfma_layout.md section 4, line 103 (unmarked, no evidence id):
"P or dS feeding the next GEMM is locked to the previous GEMM's C layout. Orient the previous GEMM so the next GEMM's
contraction index is C's element index m, never the lane index n. P then packs inside the lane: FlyDSL's forward
passes P as B of P.V with A = V^T. With the contraction index on the lane, every tile needs a cross-lane transpose."

The bf16 FlyDSL forward the page names (flash_attn_utils.py) is not on this machine; its fp8 sibling
aiter/ops/flydsl/kernels/fmha_gfx950/op_gemm.py does qk = mfma(A=K, B=Q) and pv = mfma(A=V, B=P) (read, not timed).
Measured here on a general form of the relation: one Triton attention tile loop (chain.py) in two orientations,
same math, same tiles. 'kv in-lane' = S = Q.K^T, P.V with P as A (Triton's AMD backend then gives the QK MFMA a
transposed C layout so P's kv runs over a lane's elements); 'kv on lane' = S^T = K.Q^T and P = trans(P^T), the
contraction index of P.V on C's lane index. The ISA of each is counted (LDS writes and permlanes in the kernel)
and both are timed on kbcheck's graph ruler. Outputs checked against torch SDPA (fp32), bound SNR >= 45 dB.
"""
import sys
from pathlib import Path
sys.path.insert(0, "/exp")
import kbcheck as kb

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chain  # noqa: E402

META = {"order": "attention__mfma_layout__04_4_orientation_compute_s_and_keep_p_insid",
        "page": "attention/mfma_layout.md", "statements": [103]}
CLOCK = ("/exp/aklr/aklr/plugins/aiter/provider/attention/impls/triton/paged_attention_decode_kv_split_pages_n_heads16_"
         "n_kv_heads2_head_dim64_block_size16/6070d2d9cef49ec6.json")
IN_LANE, ON_LANE = "kv in-lane (P from S's element index, no transpose)", "kv on lane (P = trans of S^T, cross-lane)"
# (batch*heads, seq, head dim, softmax, BN, stages). Isolated pairs (softmax False: P = exp2(S*sm - 4), no row
# statistics, BN 128): same atom (32x32x16), same MFMA count, no spills; the on-lane arm adds only the transpose of
# P (64-128 ds_write_b16 per kernel and the LDS reads back) and ~100 VGPRs. Full pairs (softmax True, BN 64): the
# on-lane arm also moves the row max / row sum across lanes (permlane16 swaps), duplicates QK across warps and
# spills: the whole consequence of the wrong orientation in a compiler, not the transpose alone.
# Axes: head dim 64/128 (P bytes per MFMA work), seq (kv steps per tile), tiles against 256 CUs (bh 16 x 1024/128 =
# 128 tiles, 4096 -> 512, bh 64 x 512 -> 256, bh 4 x 8192 -> 256).
PLACES = [(16, 1024, 64, False, 128, 2), (16, 4096, 64, False, 128, 2), (16, 1024, 128, False, 128, 1),
          (16, 4096, 128, False, 128, 1), (64, 512, 128, False, 128, 1), (4, 8192, 64, False, 128, 2),
          (16, 1024, 128, True, 64, 2), (16, 4096, 64, True, 64, 2), (64, 512, 128, True, 64, 2)]


def run():
    import torch
    clock_task = kb.Task.of_file(CLOCK)
    points, notes = [], []
    torch.manual_seed(0)
    for i, (bh, n, d, softmax, bn, stages) in enumerate(PLACES):
        q, k, v = (torch.randn(bh, n, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
        ref = chain.reference(q, k, v, softmax)
        outs = {}
        for t in (False, True):
            o = torch.empty_like(q)
            c = chain.launch(q, k, v, o, t, softmax, BN=bn, num_stages=stages)
            torch.cuda.synchronize()
            snr = float(10 * torch.log10(ref.pow(2).sum() / (o.float() - ref).pow(2).sum()))
            assert snr >= 45, (bh, n, d, softmax, t, snr)
            outs[t] = o
            notes.append(f"bh{bh} n{n} d{d} softmax={softmax} BN{bn} st{stages} {'on-lane' if t else 'in-lane'}: "
                         f"snr {snr:.1f} dB, vgpr {c.n_regs}, spills {c.n_spills}, isa {chain.isa_counts(c)}")
        kw = dict(BN=bn, num_stages=stages)
        arms = {IN_LANE: lambda: chain.launch(q, k, v, outs[False], False, softmax, **kw),
                ON_LANE: lambda: chain.launch(q, k, v, outs[True], True, softmax, **kw)}
        if i == 0:
            arms["kv in-lane, second label"] = lambda: chain.launch(q, k, v, outs[False], False, softmax, **kw)
        t = kb.time_arms(clock_task, arms, rounds=16)
        place = {"op": "attention_fwd_tile_loop", "batch_heads": bh, "seq_q": n, "seq_kv": n, "head_dim": d,
                 "row_stats": "online softmax" if softmax else "none (P = exp2(S))",
                 "tile": f"BM128 BN{bn} 4 waves {stages} stages", "compiler": "triton"}
        points.append(kb.point(place, t[IN_LANE], t[ON_LANE], labels=(IN_LANE, ON_LANE), claim="a",
                               original=False, line=103))
        if i == 0:
            points.append(kb.point(place, t[IN_LANE], t["kv in-lane, second label"],
                                   labels=(IN_LANE, "kv in-lane, second label"), control=True, line=103))
        del q, k, v, ref, outs
    return {"points": points, "notes": notes,
            "finding": "P's contraction index on the lane costs a cross-lane transpose of P (LDS b16 writes) in every "
                       "tile; the in-lane orientation is faster at every place; see points for the size"}

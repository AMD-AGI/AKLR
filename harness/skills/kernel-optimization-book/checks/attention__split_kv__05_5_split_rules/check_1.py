"""attention/split_kv.md §5 Split rules.
line 205: "At least two tiles per split, or the pipeline has nothing to overlap. (E21) On a Triton split-K decode,
halving the tile and doubling the splits at 2 tiles per split: -11%; the same CTA count with 1 tile per split: +1.8%."
line 215: "Pin every other launch parameter when sweeping splits. (E23) ... a launcher heuristic dropped num_warps
when the split count rose: +21.8%; with num_warps pinned the same split read -0.4%."
Measured on aiter's split-K sparse-MLA decode (Gluon, bf16 KV, 8 heads, d 576/512, random top-k slots in a
262144-slot pool): sglang's Triton kernel of E21/E23 is not on this machine. Arms named (BLOCK_K, splits, warps)."""
import os, sys
sys.path.insert(0, "/exp"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch

META = {"order": "attention__split_kv__05_5_split_rules", "page": "attention/split_kv.md", "statements": [205, 215]}
LOGITS = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/hip/fp8_paged_mqa_logits_page_size64_n_heads32/2abcc1688769e0b3.json"
SNR_MIN = 40.0  # dB against an fp32 torch reference; every arm read 51-53 dB at the original place


def run():
    import smla_arms as A
    task = kb.Task(kb.schema_text(LOGITS, workloads=[{"batch": 1, "n_pages": 50264, "max_blocks": 4845,
                                                      "max_seq_len": 310080}]))  # its clock only
    points, notes = [], []
    places = [(6, 2048, True), (1, 2048, False), (32, 2048, False), (6, 512, False), (1, 512, False)]
    for nq, topk, original in places:
        with kb.card():
            inp = A.make_inputs(nq, 8, topk)
            ref = A.reference(inp)
        s2 = topk // 128          # BLOCK_K 64, two tiles per split
        cfgs = {"2t": (64, s2, 4), "half": (32, 2 * s2, 4), "1t": (64, 2 * s2, 4)}
        if original:
            cfgs["2t_copy"] = (64, s2, 4)
            cfgs["1t_w8"] = (64, 2 * s2, 8)
            cfgs["2t_w8"] = (64, s2, 8)
        arms = {}
        for key, (bk, s, nw) in cfgs.items():
            call = A.arm(inp, s, bk, nw)
            with kb.card():
                o = call(); torch.cuda.synchronize()
                snr = A.snr_db(o, ref)
            assert snr > SNR_MIN, (nq, topk, key, snr)
            notes.append(f"q{nq} k{topk} {key} {snr:.1f}dB")
            arms[key] = call
        t = kb.time_arms(task, arms)
        base = {"op": "sparse_mla_decode", "heads": 8, "n_queries": nq, "topk": topk}
        ctas2 = nq * s2
        points.append(kb.point({**base, "ctas_a": 2 * ctas2, "ctas_b": ctas2}, t["half"], t["2t"],
                               labels=(f"BLOCK_K 32 x {2*s2} splits (2 tiles/split)", f"BLOCK_K 64 x {s2} splits (2 tiles/split)"),
                               claim="a", original=original, line=205))
        points.append(kb.point({**base, "ctas_a": ctas2, "ctas_b": 2 * ctas2}, t["2t"], t["1t"],
                               labels=(f"BLOCK_K 64 x {s2} splits (2 tiles/split)", f"BLOCK_K 64 x {2*s2} splits (1 tile/split)"),
                               claim="a", original=original, line=205))
        # the same CTA count and keys: one 64-key tile per split against two 32-key tiles per split
        points.append(kb.point({**base, "ctas": 2 * ctas2}, t["half"], t["1t"],
                               labels=(f"BLOCK_K 32 x {2*s2} splits (2 tiles/split)", f"BLOCK_K 64 x {2*s2} splits (1 tile/split)"),
                               claim="a", original=original, line=205))
        if original:
            points.append(kb.point(base, t["2t"], t["2t_copy"], labels=("BLOCK_K 64 x 16 splits", "same, copy"),
                                   control=True, line=205))
            points.append(kb.point({**base, "splits": 32}, t["1t"], t["1t_w8"],
                                   labels=("32 splits, 4 warps", "32 splits, 8 warps"), original=False, line=215))
            points.append(kb.point({**base, "splits": 16}, t["2t"], t["2t_w8"],
                                   labels=("16 splits, 4 warps", "16 splits, 8 warps"), original=False, line=215))
            points.append(kb.point({**base, "arms": "16 splits 4 warps vs 32 splits 8 warps"}, t["2t"], t["1t_w8"],
                                   labels=("16 splits, 4 warps", "32 splits, 8 warps (warps not pinned)"), original=False, line=215))
    return {"points": points, "finding": "; ".join(notes)}

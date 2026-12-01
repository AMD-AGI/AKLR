"""attention/split_kv.md §5 Split rules, line 211: "Tiles per split jump at divisibility boundaries.
ceil(n / (splits x tile)) steps by a whole round. (E22) On a Triton split-K decode, widening the key set by 5 columns
past a boundary cost 12-20%; by 64 columns 5-12%. Part of the +5 cost is the odd width: (E56) an odd key count cost
7-9% at an unchanged tile count, because Triton then splits the 16 B loads of the index rows into single dwords."
Measured on aiter's split-K sparse-MLA decode (Gluon, bf16 KV, 8 heads) with BLOCK_K 64 and the split count pinned,
as E56 pinned them; sglang's Triton kernel is not on this machine."""
import os, sys
sys.path.insert(0, "/exp"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch

META = {"order": "attention__split_kv__05_5_split_rules", "page": "attention/split_kv.md", "statements": [211]}
LOGITS = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/hip/fp8_paged_mqa_logits_page_size64_n_heads32/2abcc1688769e0b3.json"
SNR_MIN = 40.0


def run():
    import smla_arms as A
    task = kb.Task(kb.schema_text(LOGITS, workloads=[{"batch": 1, "n_pages": 50264, "max_blocks": 4845,
                                                      "max_seq_len": 310080}]))  # its clock only
    points, notes = [], []
    # (queries, splits): 32 splits x 64 = 2048 is a boundary (1 tile/split at 2048, 2 at 2049..4096);
    # 8 splits x 64 = 512 keys/round: 2048 is 4 tiles/split, 2053 5, 2112 5.
    for nq, splits, original in [(1, 32, True), (2, 32, True), (1, 8, False), (32, 32, False)]:
        widths = [2048, 2053, 2112, 2047, 2049, 2111] if original and nq == 1 else [2048, 2053, 2112, 2047]
        if nq == 1 and original:
            widths.append("ctl")
        arms = {}
        for w in widths:
            topk = 2048 if w == "ctl" else w
            with kb.card():
                inp = A.make_inputs(nq, 8, topk)
                ref = A.reference(inp)
                call = A.arm(inp, splits, 64, 4)
                o = call(); torch.cuda.synchronize()
                snr = A.snr_db(o, ref)
            assert snr > SNR_MIN, (nq, splits, w, snr)
            arms[str(w)] = call
        t = kb.time_arms(task, arms)
        base = {"op": "sparse_mla_decode", "heads": 8, "n_queries": nq, "splits": splits, "block_k": 64}
        def cmp(a, b, claim, orig):
            ta = -(-int(a) // (splits * 64)); tb = -(-int(b) // (splits * 64))
            points.append(kb.point({**base, "keys_a": int(a), "keys_b": int(b), "tiles_per_split_a": ta,
                                    "tiles_per_split_b": tb}, t[a], t[b],
                                   labels=(f"{a} keys ({ta} tiles/split)", f"{b} keys ({tb} tiles/split)"),
                                   claim=claim, original=orig, line=211))
        cmp("2048", "2053", "a", original)   # +5 past the boundary
        cmp("2048", "2112", "a", original)   # +64 past the boundary
        cmp("2048", "2047", "a", original)   # odd width, same tile count
        if "2049" in arms:
            cmp("2112", "2049", "a", original)   # odd, same tile count as 2112
            cmp("2112", "2111", "a", original)
            points.append(kb.point(base | {"keys": 2048}, t["2048"], t["ctl"], labels=("2048 keys", "2048 keys, copy"),
                                   control=True, line=211))
    return {"points": points, "finding": "key-count widening at pinned splits and BLOCK_K"}

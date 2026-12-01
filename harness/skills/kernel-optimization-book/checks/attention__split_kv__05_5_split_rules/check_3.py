"""attention/split_kv.md §5 Split rules, line 218: "An output that is not a reduction splits with zero merge.
Index-score logits [rows, Skv] split along KV write disjoint column ranges, bit-identical. (E24) In a Gluon kernel,
1 -> 32 splits: 820 -> 73 us; with 1-2 waves per workgroup the curve flattened at about 4 workgroups per CU."
Measured on the kernel of E24 as it is in this aiter (`_gluon_fp8_mqa_logits_kernel`, gfx950, 2 waves a workgroup,
BLOCK_KV 64), 32 heads x 128, fp8, causal row ends; the split count `_gfx950_kv_splits` returns is pinned per arm
(this aiter's own pick is its 'default' arm). Workgroups = ceil(rows / block_m) x splits; the launcher takes
block_m 2 once ceil(rows/2) x splits >= 1024."""
import os, sys
sys.path.insert(0, "/exp"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kbcheck as kb
import torch

META = {"order": "attention__split_kv__05_5_split_rules", "page": "attention/split_kv.md", "statements": [218]}
LOGITS = "/exp/aklr/aklr/plugins/aiter/provider/mla/impls/hip/fp8_paged_mqa_logits_page_size64_n_heads32/2abcc1688769e0b3.json"


def wgs(rows, s):
    bm = 2 if rows >= 2 and (rows > 4096 or -(-rows // 2) * s >= 1024) else 1
    return -(-rows // bm) * s


def run():
    import logits_arms as L
    task = kb.Task(kb.schema_text(LOGITS, workloads=[{"batch": 1, "n_pages": 50264, "max_blocks": 4845,
                                                      "max_seq_len": 310080}]))  # its clock only
    points, notes = [], []
    # (rows, keys, split counts, original)
    places = [(33, 156001, [1, 8, 16, 32, 48], True), (1, 156001, [1, 32, 256, 1024], False),
              (4, 156001, [1, 32, 256], False), (33, 16384, [1, 8, 32], False), (256, 65536, [1, 4], False)]
    for rows, keys, splits, original in places:
        inp = L.make_inputs(rows, keys)
        mask = torch.arange(keys, device="cuda")[None] < inp["ends"][:, None]
        arms = {}
        with kb.card():
            ref = L.arm(inp, 1)().clone()
            for s in splits + [None]:
                o = L.arm(inp, s)(); torch.cuda.synchronize()
                same = bool(torch.equal(o[mask], ref[mask]))
                notes.append(f"rows {rows} keys {keys} splits {s}: bit-identical to 1 split {same}")
                assert same, notes[-1]
                arms[str(s)] = L.arm(inp, s)
        if original:
            arms["32c"] = L.arm(inp, 32)
        t = kb.time_arms(task, arms)
        dflt = L.default_splits(rows, keys)
        base = {"op": "fp8_mqa_logits", "heads": 32, "head_dim": 128, "rows": rows, "keys": keys}
        for s in splits[1:]:
            points.append(kb.point({**base, "splits_a": s, "wg_per_cu_a": round(wgs(rows, s) / 256, 2)},
                                   t[str(s)], t["1"], labels=(f"KV split {s}, disjoint columns", "no KV split"),
                                   claim="a", original=original and s == 32, line=218))
        for x, y in zip(splits[1:], splits[2:]):
            # the flattening: past ~4 workgroups per CU more splits should buy nothing
            claim = "tie" if wgs(rows, x) / 256 >= 4 else None
            points.append(kb.point({**base, "splits_a": x, "splits_b": y, "wg_per_cu_a": round(wgs(rows, x) / 256, 2),
                                    "wg_per_cu_b": round(wgs(rows, y) / 256, 2)}, t[str(y)], t[str(x)],
                                   labels=(f"KV split {y}", f"KV split {x}"), claim=claim, original=original, line=218))
        points.append(kb.value({**base, "splits": dflt, "arm": "aiter default"}, t["None"],
                               what=f"time at aiter's own split pick ({dflt})"))
        if original:
            points.append(kb.value({**base, "splits": 1}, t["1"], what="time, no KV split", claimed=820.0,
                                   original=True, line=218))
            points.append(kb.value({**base, "splits": 32}, t["32"], what="time, 32 KV splits", claimed=73.0,
                                   original=True, line=218))
            points.append(kb.point({**base, "splits": 32}, t["32"], t["32c"], labels=("KV split 32", "same, copy"),
                                   control=True, line=218))
    return {"points": points, "finding": "; ".join(n for n in notes if "None" in n or "32:" in n)}

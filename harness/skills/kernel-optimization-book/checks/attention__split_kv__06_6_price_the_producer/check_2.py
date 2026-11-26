"""attention/split_kv.md §6 "Price the producer", line 232:

"A plain gather with the same row width and index pattern shows what the pattern allows (in Triton, random 512 B
rows ran 33% faster than rows 4.5 lines wide (576 B), and aligning those did not help (E27)), but it is not a
ceiling: a tuned FlyDSL decode producer ran 5.9–9.5% faster than the plain Triton gather built to bound it (E28)."

Part A (E27): a plain Triton gather (gather.py: each program folds its share of a token's top-k rows into column sums,
128 programs per token) of random distinct rows per token, top-k 2048, from a pool of 1,000,000 rows (576 MB at
576 B, E27's pool) and of 98304 rows (the op's pool at 48 tokens): 512 B rows against 576 B rows, 576 B rows at a
640 B stride against the packed 576 B, 640 B rows (5 whole lines) against 576 B; 8, 48, 128 and 256 tokens.
Part B (E28): the delivered FlyDSL sparse-MLA decode (3011c94c: producer and split merge in one launch; at 256 tokens
one split, no merge) against the same plain gather of 576 B rows on the op's own pool and indices, 8..256 tokens.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/exp")
import kbcheck as kb
import common as C
import gather

META = {"order": "attention__split_kv__06_6_price_the_producer", "page": "attention/split_kv.md",
        "statements": [232]}

POOL_ROWS = 1_000_000


def part_a(points, torch):
    t = C.task([48])
    gen = torch.Generator(device="cuda").manual_seed(0)
    pools = {}
    for stride in (128, 144, 160):  # int32 words: 512, 576, 640 B
        pools[stride] = torch.randint(-2**30, 2**30, (POOL_ROWS, stride), dtype=torch.int32, device="cuda",
                                      generator=gen)
    places = [(8, POOL_ROWS), (48, POOL_ROWS), (128, POOL_ROWS), (256, POOL_ROWS), (48, 98304)]
    arms = {}
    for n, rows in places:
        idx = torch.stack([torch.randperm(rows, device="cuda", generator=gen)[:2048] for _ in range(n)]).int()
        key = f"n{n} pool{rows}"
        arms[f"{key} 512B"] = gather.make(pools[128][:rows], idx, words=128, splits=128)[0]
        arms[f"{key} 576B"] = gather.make(pools[144][:rows], idx, words=144, splits=128)[0]
        arms[f"{key} 576B@640"] = gather.make(pools[160][:rows], idx, words=144, splits=128)[0]
        arms[f"{key} 640B"] = gather.make(pools[160][:rows], idx, words=160, splits=128)[0]
    arms["n48 pool1000000 576B again"] = arms["n48 pool1000000 576B"]
    tm = kb.time_arms(t, arms, rounds=16)
    for n, rows in places:
        key = f"n{n} pool{rows}"
        pl = {"op": "plain gather", "kernel": "Triton, 128 programs per token", "n_tokens": n, "topk": 2048,
              "pool_rows": rows, "pool_mb_576": round(rows * 576 / 1e6, 1)}
        orig = (n, rows) == (48, POOL_ROWS)
        points.append(kb.point(dict(pl, rows_compared="512 B vs 576 B"), tm[f"{key} 512B"], tm[f"{key} 576B"],
                               labels=("512 B rows (4 lines)", "576 B rows (4.5 lines, 5 touched)"), claim="a",
                               original=orig, line=232))
        points.append(kb.point(dict(pl, rows_compared="576 B at 640 B stride vs packed"), tm[f"{key} 576B@640"],
                               tm[f"{key} 576B"], labels=("576 B rows at a 640 B stride (line-aligned)",
                                                         "576 B rows packed"), claim="tie", original=orig, line=232))
        points.append(kb.point(dict(pl, rows_compared="640 B vs 576 B"), tm[f"{key} 640B"], tm[f"{key} 576B"],
                               labels=("640 B rows read whole (5 lines)", "576 B rows packed"), claim="tie",
                               original=orig, line=232))
        print(key, {k.split()[-1]: round(kb.statistics.median(v), 2) for k, v in tm.items() if k.startswith(key + " ")},
              flush=True)
    points.append(kb.point({"op": "plain gather", "n_tokens": 48, "pool_rows": POOL_ROWS},
                           tm["n48 pool1000000 576B"], tm["n48 pool1000000 576B again"],
                           labels=("576 B gather", "576 B gather, second label"), control=True, line=232))


def part_b(points, torch):
    ns = (8, 18, 48, 78, 128, 256)
    t = C.task(ns)
    d = C.arm("delivered")
    arms = {}
    for n in ns:
        call = t.kernel_call(C.case_of(t, n))
        arms[f"fly n{n}"] = lambda call=call: d.run(**call)
        arms[f"gather n{n}"] = gather.make(call["kv_cache"].view(torch.int32), call["topk_indices"], words=144,
                                           splits=128)[0]
    tm = kb.time_arms(t, arms, rounds=16)
    for n in ns:
        points.append(kb.point(C.place(n), tm[f"fly n{n}"], tm[f"gather n{n}"],
                               labels=("FlyDSL decode call (producer + in-launch merge)",
                                       "plain Triton gather of the same rows, no compute"), claim="a",
                               original=n in (18, 48, 78), line=232))
        print(n, round(kb.statistics.median(tm[f"fly n{n}"]), 2), round(kb.statistics.median(tm[f"gather n{n}"]), 2),
              flush=True)


def run():
    import torch
    points = []
    part_a(points, torch)
    part_b(points, torch)
    return {"points": points, "finding": "see points: plain gather row widths, and FlyDSL call against the gather"}

# SPDX-License-Identifier: MIT
"""The BF16 fused MoE kernel of a schema file on routings a uniform draw does not reach.

    moe_routing_check.py <schema.json> <out.json>

Every token on the same experts, a few hot experts, a skewed draw, one expert with exactly 16, 17, 32 or 33 routes or
with every token; and padded routes (ids outside [0, E), as sglang marks padded rows with -1). A case is bad when the
kernel is below 45 dB SQNR against the contract's reference, not finite, or not bitwise repeatable; a padded case
also when a row without a valid route is not zero. Exit 1 with any bad case.
"""

import importlib.util
import json
import math
import sys
import tempfile
from pathlib import Path

import torch

BENCHMARKS = Path(__file__).resolve().parents[2]
if str(BENCHMARKS) not in sys.path:  # started by its path, as in a pod: benchmarks/ holds the packages
    sys.path.insert(0, str(BENCHMARKS))
from utils.files import write_json

from rl_e2e.gates.run_pr_rl_gates import MOE_CHECK_SHAPE

D, INTER, E, TOPK = (MOE_CHECK_SHAPE[name] for name in ("model_dim", "inter_dim", "n_experts", "topk"))
DEV = "cuda"
MIN_SQNR = 45.0
REPEATS = 8


def load_kernel(schema_path):
    """The kernel's run(), and the token counts of the schema's workloads."""
    schema = json.loads(Path(schema_path).read_text())
    tmp = Path(tempfile.mkdtemp(prefix="moe_kernel_"))
    for s in schema["kernel"]["sources"]:
        (tmp / s["path"]).write_text(s["content"])
    spec = importlib.util.spec_from_file_location("moe_kernel", tmp / "kernel.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.run, [w["axes"]["n_tokens"] for w in schema["workloads"]]


def with_hot(m, gen, expert, count):
    """`count` random tokens route to `expert`; every other route is a uniform draw from the other experts."""
    others = torch.tensor([e for e in range(E) if e != expert])
    hot_rows = set(torch.randperm(m, generator=gen)[:count].tolist())
    rows = []
    for t in range(m):
        k = TOPK - 1 if t in hot_rows else TOPK
        row = others[torch.randperm(E - 1, generator=gen)[:k]]
        if t in hot_rows:
            row = torch.cat([row, torch.tensor([expert])])[torch.randperm(TOPK, generator=gen)]
        rows.append(row)
    return torch.stack(rows)


def routings(m, gen):
    perm = lambda: torch.randperm(E, generator=gen)
    out = {"uniform": torch.stack([perm()[:TOPK] for _ in range(m)])}
    out["same8"] = torch.stack([torch.randperm(TOPK, generator=gen) for _ in range(m)])
    hot = []
    for _ in range(m):
        two = torch.randperm(4, generator=gen)[:2]
        rest = 4 + torch.randperm(E - 4, generator=gen)[: TOPK - 2]
        row = torch.cat([two, rest])
        hot.append(row[torch.randperm(TOPK, generator=gen)])
    out["hot4"] = torch.stack(hot)
    p = 1.0 / torch.arange(1, E + 1, dtype=torch.float64) ** 1.2
    out["zipf"] = torch.stack(
        [torch.multinomial(p, TOPK, replacement=False, generator=gen) for _ in range(m)]
    )
    out["last8"] = torch.stack([E - TOPK + torch.randperm(TOPK, generator=gen) for _ in range(m)])
    # one expert with as many routes as a block holds, and one more
    for count, expert in ((16, 0), (17, 255), (32, 100), (33, 31)):
        if m >= count:
            out[f"exact{count}"] = with_hot(m, gen, expert, count)
    out["one_all"] = with_hot(m, gen, 137, m)
    return out


def sqnr(out, ref):
    err = (out.float() - ref.float()).pow(2).sum().item()
    return float("inf") if err == 0 else 10 * math.log10(ref.float().pow(2).sum().item() / err)


def runs(run, x, w1s, w2s, tw, ids, m):
    outs = []
    for _ in range(REPEATS):
        out = torch.full((m, D), float("nan"), dtype=torch.bfloat16, device=DEV)
        run(hidden_states=x, w1=w1s, w2=w2s, topk_weights=tw, topk_ids=ids, out_dtype=torch.bfloat16, out=out)
        torch.cuda.synchronize()
        outs.append(out)
    return outs


def masked_reference(reference, x, w1, w2, tw, ids):
    """The reference with every route outside [0, E) dropped: its weight 0, its id an expert the row does not use."""
    ids, tw = ids.clone(), tw.clone()
    bad = is_invalid(ids)
    for t in range(ids.shape[0]):
        used = set(ids[t][~bad[t]].tolist())
        free = [e for e in range(E) if e not in used]
        for k in range(TOPK):
            if bad[t, k]:
                ids[t, k] = free.pop()
    tw[bad.to(tw.device)] = 0
    return reference(hidden_states=x, w1=w1, w2=w2, topk_weights=tw, topk_ids=ids.to(DEV, torch.int32))["out"]


def is_invalid(ids):
    return (ids < 0) | (ids >= E)


def padded_routings(m, gen, cases, tw):
    """{name: (ids, weights)} with routes outside [0, E)."""
    tw_rand = torch.softmax(torch.randn(m, TOPK, generator=gen), -1).to(DEV, torch.float32)
    padded = {"padded_all": (torch.full((m, TOPK), -1, dtype=torch.int64), tw_rand)}
    if m >= 4:
        # as sglang marks padded rows under DP attention: the last rows' ids -1, their weights 0
        ids, zeroed = cases["uniform"].clone(), tw.clone()
        ids[-2:] = -1
        zeroed[-2:] = 0
        padded["padded_last2"] = (ids, zeroed)
        padded["padded_last2_w"] = (ids, tw_rand)  # with non-zero weights on the padded rows
    # scattered invalid ids on a quarter of a skewed routing's routes
    hit = torch.rand(m, TOPK, generator=gen) < 0.25
    junk = torch.tensor([-1, -7, E, 1000, 2**31 - 1])[torch.randint(0, 5, (m, TOPK), generator=gen)]
    padded["padded_mixed_zipf"] = (torch.where(hit, junk, cases["zipf"]), tw_rand)
    ids = cases["one_all"].clone()
    ids[: m // 2, 0] = -1
    padded["padded_one_all"] = (ids, tw_rand)
    return padded


def judge(name, outs, ref, ids):
    """A case's row: the kernel's outputs of one input against the reference."""
    out, valid = outs[0], ~is_invalid(ids).all(dim=1).to(DEV)
    row = {
        "m": ids.shape[0],
        "routing": name,
        "max_routes_per_expert": int(torch.bincount(ids[~is_invalid(ids)], minlength=E).max()),
        "sqnr_db": round(sqnr(out[valid], ref[valid]), 2) if valid.any() else None,
        "pad_rows_are_zero": bool((out[~valid] == 0).all()),
        "finite": bool(torch.isfinite(out.float()).all()),
        "repeatable": all(torch.equal(out, other) for other in outs[1:]),
    }
    is_accurate = row["sqnr_db"] is None or row["sqnr_db"] >= MIN_SQNR
    row["bad"] = not (is_accurate and row["pad_rows_are_zero"] and row["finite"] and row["repeatable"])
    return row


def main():
    from aiter.ops.shuffle import shuffle_weight

    from aklr.plugins.aiter.provider.fused_moe_bf16.reference import FusedMoeBf16Reference

    run, rows = load_kernel(sys.argv[1])
    reference = FusedMoeBf16Reference().reference
    gen = torch.Generator().manual_seed(7)
    w1 = (torch.randn(E, 2 * INTER, D, generator=gen) * 0.03).to(DEV, torch.bfloat16)
    w2 = (torch.randn(E, D, INTER, generator=gen) * 0.03).to(DEV, torch.bfloat16)
    w1s, w2s = shuffle_weight(w1, (16, 16)), shuffle_weight(w2, (16, 16))
    w1s.is_shuffled = w2s.is_shuffled = True
    results = []
    for m in rows:
        x = torch.randn(m, D, generator=gen).to(DEV, torch.bfloat16)
        tw = torch.softmax(torch.randn(m, TOPK, generator=gen), -1).to(DEV, torch.float32)
        cases = routings(m, gen)
        inputs = {name: (ids, tw) for name, ids in cases.items()} | padded_routings(m, gen, cases, tw)
        for name, (ids, weights) in inputs.items():
            outs = runs(run, x, w1s, w2s, weights, ids.to(DEV, torch.int32), m)
            row = judge(name, outs, masked_reference(reference, x, w1, w2, weights, ids), ids)
            results.append(row)
            if row["bad"]:
                print("[BAD]", json.dumps(row), flush=True)
    bad = sum(row["bad"] for row in results)
    print(f"moe_routing_check: {len(results)} cases, {bad} bad", flush=True)
    write_json(sys.argv[2], {"cases": len(results), "bad": bad, "results": results})
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

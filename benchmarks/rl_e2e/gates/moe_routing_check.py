# SPDX-License-Identifier: MIT
"""The bf16 fused MoE kernel of a definition file on routings a uniform draw does not reach: every token on the same
experts, a few hot experts, a skewed draw, one expert with exactly 16, 17, 32 or 33 routes or with every token, and
padded routes (ids outside [0, 256), as sglang marks padded rows with -1). Per case: SQNR of the kernel and of aiter
against the contract's reference, whether the output is finite, and whether repeated runs give the same bytes.
A case is bad below 45 dB, non-finite or not repeatable; a padded case also when a padded row is not zero.

    python3 moe_routing_check.py <definition.json> <out.json> [<other definition.json to time beside it>]

MOE_TIME=1 also times the kernel (and the other file's kernel) against aiter at every row, on the uniform and the
Zipf routing, with AKLR's CUDA-graph timer (cache flushed before each call).
"""

import importlib.util
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import torch

D, INTER, E, TOPK = 2048, 512, 256, 8
DEV = "cuda"
MIN_SQNR = 45.0
REPEATS = 8


def load_kernel(schema_path, tag):
    schema = json.loads(Path(schema_path).read_text())
    tmp = Path(tempfile.mkdtemp(prefix=f"moe_kernel_{tag}_"))
    for s in schema["kernel"]["sources"]:
        (tmp / s["path"]).write_text(s["content"])
    spec = importlib.util.spec_from_file_location(f"moe_kernel_{tag}", tmp / "kernel.py")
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
    # adversarial: one expert with exactly 16, 17, 32, 33 routes (a block boundary and one past it), or every token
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
    ids = ids.clone().cpu()
    tw = tw.clone()
    bad = (ids < 0) | (ids >= E)
    for t in range(ids.shape[0]):
        used = set(ids[t][~bad[t]].tolist())
        free = [e for e in range(E) if e not in used]
        for k in range(TOPK):
            if bad[t, k]:
                ids[t, k] = free.pop()
    tw[bad.to(tw.device)] = 0
    return reference(hidden_states=x, w1=w1, w2=w2, topk_weights=tw, topk_ids=ids.to(DEV, torch.int32))["out"]


def main():
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe
    from aiter.ops.shuffle import shuffle_weight

    import aklr.core.utils.testing  # noqa: F401  (registers AKLR's tracer before the first GPU use)
    from aklr.core.utils.testing import bench_cudagraph
    from aklr.plugins.aiter.provider.fused_moe_bf16.reference import FusedMoeBf16Reference

    run, rows = load_kernel(sys.argv[1], "new")
    other = load_kernel(sys.argv[3], "old")[0] if len(sys.argv) > 3 else None
    timing = os.environ.get("MOE_TIME") == "1"
    reference = FusedMoeBf16Reference().reference
    gen = torch.Generator().manual_seed(7)
    w1 = (torch.randn(E, 2 * INTER, D, generator=gen) * 0.03).to(DEV, torch.bfloat16)
    w2 = (torch.randn(E, D, INTER, generator=gen) * 0.03).to(DEV, torch.bfloat16)
    w1s, w2s = shuffle_weight(w1, (16, 16)), shuffle_weight(w2, (16, 16))
    w1s.is_shuffled = w2s.is_shuffled = True
    aiter = lambda x, tw, ids: fused_moe(
        x, w1s, w2s, tw, ids, activation=ActivationType.Silu, quant_type=QuantType.No
    )
    results, worst, times = [], {}, []
    for m in rows:
        x = torch.randn(m, D, generator=gen).to(DEV, torch.bfloat16)
        tw = torch.softmax(torch.randn(m, TOPK, generator=gen), -1).to(DEV, torch.float32)
        cases = routings(m, gen)
        for name, ids_cpu in cases.items():
            ids = ids_cpu.to(DEV, torch.int32)
            ref = reference(hidden_states=x, w1=w1, w2=w2, topk_weights=tw, topk_ids=ids)["out"]
            outs = runs(run, x, w1s, w2s, tw, ids, m)
            base = aiter(x, tw, ids)
            row = {
                "m": m,
                "routing": name,
                "max_routes_per_expert": int(torch.bincount(ids_cpu.reshape(-1), minlength=E).max()),
                "kernel_sqnr_db": round(sqnr(outs[0], ref), 2),
                "aiter_sqnr_db": round(sqnr(base, ref), 2),
                "kernel_finite": bool(torch.isfinite(outs[0].float()).all()),
                "kernel_repeatable": all(torch.equal(outs[0], o) for o in outs[1:]),
            }
            row["bad"] = not (
                row["kernel_sqnr_db"] >= MIN_SQNR and row["kernel_finite"] and row["kernel_repeatable"]
            )
            if other is not None and name == "uniform":
                # informational: the other file's kernel on a routing it serves, compared bytewise
                row["equal_to_other"] = torch.equal(outs[0], runs(other, x, w1s, w2s, tw, ids, m)[0])
            results.append(row)
            for key in ("kernel_sqnr_db", "aiter_sqnr_db"):
                worst[key] = min(worst.get(key, float("inf")), row[key])
            if row["bad"]:
                print("[BAD]", json.dumps(row), flush=True)
        # padded routes: ids outside [0, E) contribute nothing; a row with no valid route is zero
        tw_rand = torch.softmax(torch.randn(m, TOPK, generator=gen), -1).to(DEV, torch.float32)
        padded = {}
        if m >= 4:
            # as sglang marks padded rows under DP attention: the last two rows' ids -1, their weights 0
            ids = cases["uniform"].clone()
            ids[-2:] = -1
            twp = tw.clone()
            twp[-2:] = 0
            padded["padded_last2"] = (ids, twp)
            padded["padded_last2_w"] = (ids, tw_rand)  # the same with non-zero weights on the padded rows
        padded["padded_all"] = (torch.full((m, TOPK), -1, dtype=torch.int64), tw_rand)
        # scattered invalid ids (-1, -7, 256, 1000, 2**31 - 1) on a quarter of a skewed routing's routes
        ids = cases["zipf"].clone()
        hit = torch.rand(m, TOPK, generator=gen) < 0.25
        junk = torch.tensor([-1, -7, E, 1000, 2**31 - 1])[torch.randint(0, 5, (m, TOPK), generator=gen)]
        padded["padded_mixed_zipf"] = (torch.where(hit, junk, ids), tw_rand)
        ids = cases["one_all"].clone()
        ids[: m // 2, 0] = -1
        padded["padded_one_all"] = (ids, tw_rand)
        for name, (ids_cpu, twp) in padded.items():
            ids = ids_cpu.to(DEV, torch.int32)
            invalid_rows = ((ids_cpu < 0) | (ids_cpu >= E)).all(dim=1)
            row = {"m": m, "routing": name, "invalid_routes": int(((ids_cpu < 0) | (ids_cpu >= E)).sum())}
            try:
                outs = runs(run, x, w1s, w2s, twp, ids, m)
                ref = masked_reference(reference, x, w1, w2, twp, ids_cpu)
                valid = ~invalid_rows.to(DEV)
                row["kernel_valid_rows_sqnr_db"] = (
                    round(sqnr(outs[0][valid], ref[valid]), 2) if valid.any() else None
                )
                row["kernel_pad_rows_abs_max"] = (
                    float(outs[0][~valid].float().abs().nan_to_num(nan=1e30).max()) if (~valid).any() else 0.0
                )
                row["kernel_finite"] = bool(torch.isfinite(outs[0].float()).all())
                row["kernel_repeatable"] = all(torch.equal(outs[0], o) for o in outs[1:])
                if name == "padded_last2":
                    base = aiter(x, twp, ids)
                    row["aiter_valid_rows_sqnr_db"] = round(sqnr(base[valid], ref[valid]), 2)
                    row["aiter_pad_rows_abs_max"] = float(base[~valid].float().abs().max())
                ok_sqnr = (
                    row["kernel_valid_rows_sqnr_db"] is None or row["kernel_valid_rows_sqnr_db"] >= MIN_SQNR
                )
                row["bad"] = not (
                    ok_sqnr
                    and row["kernel_pad_rows_abs_max"] == 0
                    and row["kernel_finite"]
                    and row["kernel_repeatable"]
                )
            except Exception as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"[:300]
                row["bad"] = True
            results.append(row)
            if row["bad"]:
                print("[BAD]", json.dumps(row), flush=True)
        if timing:
            for name in ("uniform", "zipf"):
                ids = cases[name].to(DEV, torch.int32)
                out = torch.empty((m, D), dtype=torch.bfloat16, device=DEV)
                call = dict(
                    hidden_states=x, w1=w1s, w2=w2s, topk_weights=tw, topk_ids=ids, out_dtype=torch.bfloat16
                )
                t = {"m": m, "routing": name}
                t["aiter_us"] = round(
                    1000 * bench_cudagraph(lambda x=x, tw=tw, ids=ids: aiter(x, tw, ids)), 2
                )
                t["kernel_us"] = round(
                    1000 * bench_cudagraph(lambda call=call, out=out: run(**call, out=out)), 2
                )
                if other is not None:
                    t["other_us"] = round(
                        1000 * bench_cudagraph(lambda call=call, out=out: other(**call, out=out)), 2
                    )
                t["speedup"] = round(t["aiter_us"] / t["kernel_us"], 3)
                times.append(t)
                print("[TIME]", json.dumps(t), flush=True)
    bad = [r for r in results if r["bad"]]
    summary = {"cases": len(results), "bad": len(bad), "worst": worst}
    eq = [r["equal_to_other"] for r in results if "equal_to_other" in r]
    if eq:
        summary["uniform_equal_to_other"] = f"{sum(eq)}/{len(eq)}"
    for name in sorted({r["routing"] for r in results}):
        sel = [r for r in results if r["routing"] == name]
        if name.startswith("padded"):
            vals = [
                r.get("kernel_valid_rows_sqnr_db")
                for r in sel
                if r.get("kernel_valid_rows_sqnr_db") is not None
            ]
            summary[name] = {
                "n": len(sel),
                "bad": sum(r["bad"] for r in sel),
                "min_valid_rows_sqnr": min(vals) if vals else None,
                "max_pad_rows_abs": max(r.get("kernel_pad_rows_abs_max", float("nan")) for r in sel),
            }
            continue
        summary[name] = {
            "n": len(sel),
            "bad": sum(r["bad"] for r in sel),
            "min_kernel_sqnr": min(r["kernel_sqnr_db"] for r in sel),
            "min_aiter_sqnr": min(r["aiter_sqnr_db"] for r in sel),
            "all_repeatable": all(r["kernel_repeatable"] for r in sel),
            "max_routes_per_expert": max(r["max_routes_per_expert"] for r in sel),
        }
    print("[SUMMARY]", json.dumps(summary), flush=True)
    Path(sys.argv[2]).write_text(
        json.dumps({"summary": summary, "results": results, "times": times}, indent=1)
    )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

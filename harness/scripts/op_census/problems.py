# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Candidate AKLR problems from one served point: its timing census, a shape pass and an AKLR checkout, by rules of
the ops' signatures (no table of kernel names).

Each hot kernel's launch groups (shapes.hot) are read by the rule of the op that launched them (RULES): the facts its
dims give (rows, model dims, dtypes) and the contracts that could serve it. A schema matches where its constant
axes equal those facts and its input dtypes and attrs agree. The groups that land on one variant make one problem:

  add_rows      the variant exists and misses rows the point runs: a definition row each, which an existing schema
                takes (the Shepherd's optimize playbook works from a schema on main)
  new_variant   the contract has schemas, none with these constants and dtypes: a new definition, written by hand
  no_contract   no contract fits the op: a contract and route first, by hand
  manual        launched with no op around it (no dims), or dims the rule does not read: confirmed by hand
  covered       every row measured
  no_data       not launched in the shape pass: no shape, nothing filled in
  not_a_problem pure communication

A kernel that runs several shapes (one GEMM kernel serving two projections) is read a group at a time, and its share
is given whole beside each problem as an upper bound, never split by guess. The kernels on a MoE op's path (router
GEMM, top-k, sorting) join its problem: AKLR's MoE contracts serve the whole block.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from . import coverage, shapes


def dtype(types: list | None, i: int) -> str:
    v = types[i] if types and i < len(types) else ""
    return (
        (v or "")
        .replace("c10::", "")
        .replace("Float8_e4m3fn", "float8_e4m3fn")
        .replace("BFloat16", "bfloat16")
    )


def moe_facts(g: dict, calls: dict) -> dict | None:
    """A fused MoE call (hidden, quantized hidden, w13 [E, 2I, D], w2 [E, D, I], ...) and its router's arguments."""
    d = g["dims"]
    if not d or len(d) < 4 or len(d[2]) != 3 or len(d[3]) != 3:
        return None
    f = {
        "rows": d[0][0],
        "model_dim": d[0][1],
        "n_experts": d[2][0],
        "gate_up_rows": d[2][1],
        "inter_dim": d[3][2],
        "dtype:hidden_states": dtype(g["types"], 0),
        "dtype:w1": dtype(g["types"], 2),
    }
    routed = calls.get("select_experts", {})
    sel = routed.get(f["rows"]) or next(iter(routed.values()), [])
    if sel:
        a = sel[0]["args"]
        f |= {
            "n_routed": (a.get("router_logits") or {}).get("shape", [None, None])[1],
            "dtype:correction_bias": (a.get("topk_config.correction_bias") or {}).get("dtype"),
            "attr:num_expert_group": a.get("topk_config.num_expert_group"),
            "attr:topk_group": a.get("topk_config.topk_group"),
            "_calls": sel[0]["_doc"],
        }
    return f


def gemm_facts(g: dict, calls: dict) -> dict | None:
    """A GEMM (A [m, K], B [N, K], ...): its rows, N, K, the operands' dtypes and B's layout."""
    d = g["dims"]
    if not d or len(d) < 2 or len(d[0]) != 2 or len(d[1]) != 2:
        return None
    return {
        "rows": d[0][0],
        "k": d[0][1],
        "n": d[1][0],
        "dtype:a": dtype(g["types"], 0),
        "dtype:b": dtype(g["types"], 1),
        "b_shuffled": "bpreshuffle" in (g["op"] or ""),
    }


def rows_hidden_facts(g: dict, calls: dict) -> dict | None:
    d = g["dims"]
    return {"rows": d[0][0], "hidden_size": d[0][1]} if d and len(d[0]) == 2 else None


def group_quant_facts(g: dict, calls: dict) -> dict | None:
    """A per-group quant (out [rows, hidden], x viewed as [rows * hidden / group, group], ...). The same op on x
    unviewed is a per-token quant, which no rule reads."""
    d = g["dims"]
    if not d or len(d) < 2 or len(d[0]) != 2 or len(d[1]) != 2:
        return None
    (rows, hidden), (groups, group) = d[0], d[1]
    return (
        {"rows": rows, "hidden_size": hidden} if group < hidden and groups * group == rows * hidden else None
    )


def topk_facts(g: dict, calls: dict) -> dict | None:
    d = g["dims"]
    return {"rows": d[0][0], "topk": d[2][1]} if d and len(d) > 2 and len(d[2]) == 2 else None


# (op pattern, family, facts, contracts to search, facts that must equal a schema's constant axes)
RULES = [
    (
        r"^aiter::fmoe",
        "moe",
        moe_facts,
        ("deepseek_v2_fp8_moe@1.0", "deepseek_v2_mxfp4_moe@1.0", "fused_moe@1.0"),
        ("model_dim", "n_routed", "inter_dim", "n_experts", "gate_up_rows"),
    ),
    (r"^aiter::gemm_a8w8_blockscale", "gemm", gemm_facts, ("gemm_a8w8_blockwise_scaled@1.0",), ("n", "k")),
    (r"^aiter::gemm_a16w16", "gemm", gemm_facts, ("gemm@1.0",), ("n", "k")),
    (
        r"^aiter::dynamic_per_token_scaled_quant$",
        "quant",
        group_quant_facts,
        ("per_group_quant_fp8@1.0",),
        ("hidden_size",),
    ),
    (r"^aiter::add_rmsnorm$", "norm", rows_hidden_facts, ("rmsnorm_with_add@1.0",), ("hidden_size",)),
    (r"^sgl_kernel::fast_topk_transform_fused", "topk", topk_facts, ("dsa_topk_transform@1.0",), ("topk",)),
]
COMM = re.compile(
    r"record_param_comms|all_gather|all_reduce|reduce_scatter|all_to_all|allgather|allreduce|nccl", re.I
)
FUSED_COMM = re.compile(r"fused_allreduce|allreduce_fusion", re.I)
MOE_PATH = re.compile(
    r"layers/moe/|router_gemm|moe_sorting|biased_grouped_topk|fused_append_shared|_moe_", re.I
)


def match(cover: list[dict], contracts: tuple, facts: dict, keys: tuple) -> tuple[list[dict], list[dict]]:
    """The schemas of `contracts` whose constant axes equal `facts` at `keys` (those a schema fixes: fused_moe takes
    the router's output, not the router, so it fixes no n_routed) and whose input dtypes and attrs agree, and all of
    the contracts' schemas."""
    pool = [r for r in cover if r["contract"] in contracts]
    hits = []
    for r in pool:
        if any(k in r["const"] and facts.get(k) is not None and r["const"][k] != facts[k] for k in keys):
            continue
        if "b_shuffled" in facts and facts["b_shuffled"] != ("b_shuffled" in (r["name"] or "")):
            continue
        typed = {k.split(":", 1)[1]: v for k, v in facts.items() if k.startswith("dtype:") and v}
        attrs = {k.split(":", 1)[1]: v for k, v in facts.items() if k.startswith("attr:") and v is not None}
        if any(r["inputs"].get(k, v) != v for k, v in typed.items()):
            continue
        if any(r["attrs"].get(k, v) != v for k, v in attrs.items()):
            continue
        hits.append(r)
    return hits, pool


def classify_group(g: dict, calls: dict, cover: list[dict], kernel_groups: list[dict]) -> dict:
    """One launch group (an op and its dims) by the rule of its op."""
    for pat, family, facts_of, contracts, keys in RULES:
        if not re.search(pat, g["op"]):
            continue
        facts = facts_of(g, calls)
        if not facts:
            return {
                "status": "manual",
                "family": family,
                "group": g,
                "why": f"{g['op']}: dims the rule does not read",
            }
        hits, pool = match(cover, contracts, facts, keys)
        same = [
            x
            for x in kernel_groups
            if x["op"] == g["op"]
            and (fx := facts_of(x, calls))
            and all(fx.get(k) == facts.get(k) for k in keys)
        ]
        out = {
            "family": family,
            "group": g,
            "rows": sorted({x["dims"][0][0] for x in same}),
            "facts": {k: v for k, v in facts.items() if not k.startswith("_")},
            "calls_doc": facts.get("_calls"),
        }
        if hits:
            have = coverage.measured(hits)
            return out | {
                "status": "hit",
                "contract": hits[0]["contract"],
                "variant": sorted({h["name"] for h in hits}),
                "schema_files": sorted({h["file"] for h in hits}),
                "missing_rows": [r for r in out["rows"] if r not in have],
            }
        if pool:
            return out | {
                "status": "new_variant",
                "contract": pool[0]["contract"],
                "why": f"{pool[0]['contract']}: {len(pool)} schemas, none with "
                + ", ".join(f"{k}={facts.get(k)}" for k in keys)
                + " and these dtypes",
            }
        return out | {"status": "no_contract", "why": f"no schema of {', '.join(contracts)}"}
    return {"status": "no_contract", "family": "other", "group": g, "why": f"no rule reads op {g['op']}"}


def classify(k: dict, calls: dict, cover: list[dict]) -> list[dict]:
    """A hot kernel's entries: one per distinct op and shape its launches show, or one for the kernel."""
    gs = k["shapes"]
    with_op = [g for g in gs if g["op"]]
    chain = " ".join(g["site_chain"] or "" for g in gs)
    ops = " ".join(g["op"] or "" for g in gs)
    site = next((g["site"] for g in gs if g["site"]), None)
    if k["op_class"] == "communication" or COMM.search(ops):
        if FUSED_COMM.search(k["name"] + " " + chain):
            return [
                {
                    "status": "no_contract",
                    "family": "fused_comm",
                    "group": gs[0] if gs else None,
                    "why": f"communication fused with compute, call site {site or 'unknown'}: no contract fits",
                }
            ]
        return [
            {
                "status": "not_a_problem",
                "family": "comm",
                "group": (with_op or gs or [None])[0],
                "why": "pure communication",
            }
        ]
    if not gs:
        return [
            {
                "status": "no_data",
                "family": k["op_class"],
                "group": None,
                "why": "not launched in the shape pass",
            }
        ]
    if not ops.startswith("aiter::fmoe") and MOE_PATH.search(chain + " " + ops):
        return [
            {
                "status": "moe_part",
                "family": "moe",
                "group": (with_op or gs)[0],
                "why": "on the MoE op's path",
            }
        ]
    if not with_op:
        g = gs[0]
        return [
            {
                "status": "manual",
                "family": k["op_class"],
                "group": g,
                "why": f"launched with no op around it, so no dims ({g['stage']} bs{g['bs']} x{g['launches']})"
                + (f"; call site {site}" if site else "; no call site (no stack window)"),
            }
        ]
    out, seen = [], set()
    for g in with_op:
        c = classify_group(g, calls, cover, with_op)
        # one entry a variant (its rows gathered by classify_group), one a shape where no variant is named
        shape = (
            {x: (c.get("facts") or {}).get(x) for x in ("n", "k", "hidden_size")}
            if c["status"] != "hit"
            else {}
        )
        key = json.dumps([c["status"], c.get("contract"), c.get("variant"), shape])
        if key not in seen:
            seen.add(key)
            out.append(c)
    return out


def load_calls(dirs: list[str]) -> dict:
    """fk-calls/1 documents by function (its last name), then rows: each call with the document it came from."""
    out: dict = defaultdict(lambda: defaultdict(list))
    for d in dirs:
        for f in sorted(Path(d).glob("*.calls.json")):
            doc = json.loads(f.read_text())
            fn = doc["function"].split(":")[-1].split(".")[-1]
            for i, c in enumerate(doc["calls"]):
                out[fn][c["rows"]].append(c | {"_doc": f"{f.name}#calls[{i}]"})
    return out


def problems(hot: dict, calls: dict, cover: list[dict]) -> list[dict]:
    """The hot kernels' entries merged into problems: one a variant, one a kernel where no variant is named."""
    merged: dict = {}
    for phase, rows in hot.items():
        for k in rows:
            entries = classify(k, calls, cover)
            for c in entries:
                key = (c["status"], c.get("contract"), tuple(c.get("variant") or ()))
                if c["status"] == "new_variant":
                    key += (json.dumps({x: c["facts"].get(x) for x in ("n", "k", "hidden_size")}),)
                if c["status"] in ("no_data", "manual", "no_contract", "moe_part"):
                    key += (k["name"], phase)
                p = merged.setdefault(
                    key,
                    {
                        "status": c["status"],
                        "family": c["family"],
                        "contract": c.get("contract"),
                        "variant": c.get("variant"),
                        "schema_files": c.get("schema_files"),
                        "facts": c.get("facts"),
                        "why": c.get("why"),
                        "calls_doc": c.get("calls_doc"),
                        "rows": set(),
                        "missing_rows": set(),
                        "share": 0.0,
                        "share_shared": 0.0,
                        "kernels": [],
                    },
                )
                p["rows"] |= set(c.get("rows") or ())
                p["missing_rows"] |= set(c.get("missing_rows") or ())
                p["share_shared" if len(entries) > 1 else "share"] += k["share_of_all"]
                p["kernels"].append(
                    {
                        "phase": phase,
                        "kernel": k["name"],
                        "share_of_all": k["share_of_all"],
                        "calls_per_step": k.get("calls_per_step"),
                        "shared": len(entries) > 1,
                        "group": c.get("group"),
                    }
                )
    for p in merged.values():
        if p["status"] == "hit":
            p["status"] = "add_rows" if p["missing_rows"] else "covered"
        p["rows"], p["missing_rows"] = sorted(p["rows"]), sorted(p["missing_rows"])
    moe = [
        p
        for p in merged.values()
        if p["family"] == "moe" and p["status"] in ("add_rows", "covered", "new_variant")
    ]
    for key in [key for key, p in merged.items() if p["status"] == "moe_part"]:
        part = merged.pop(key)
        if len(moe) == 1:  # AKLR's MoE contract serves the whole block: its other kernels are this problem's
            moe[0].setdefault("parts", []).extend(part["kernels"])
            moe[0]["share_parts"] = moe[0].get("share_parts", 0.0) + part["share"] + part["share_shared"]
        else:
            merged[key] = part | {
                "status": "manual",
                "why": "on a MoE op's path, but no single MoE problem to join",
            }
    order = ["add_rows", "new_variant", "no_contract", "manual", "covered", "no_data", "not_a_problem"]
    return sorted(
        merged.values(), key=lambda p: (order.index(p["status"]), -(p["share"] + p["share_shared"]))
    )


LABEL = {
    "add_rows": "add rows to an existing schema",
    "new_variant": "new variant (by hand)",
    "no_contract": "new contract and route (by hand)",
    "manual": "confirm by hand",
    "covered": "covered",
    "no_data": "no data",
    "not_a_problem": "not a problem (pure communication)",
}


def cut(v, n: int) -> str:
    v = str(v)
    return v if len(v) <= n else v[: n - 1] + "…"


def render(notes: list[str], plist: list[dict]) -> str:
    out = ["# Candidate problems", "", *[f"- {n}" for n in notes], ""]
    out += [
        "| # | verdict | hot kernels (phase) | shape and dtype (shape pass) | share of all GPU time | calls a step "
        "| AKLR coverage | evidence |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for i, p in enumerate((p for p in plist if p["status"] != "no_data"), 1):
        ks = p["kernels"]
        g = next((k["group"] for k in ks if k["group"] and k["group"]["dims"]), None) or ks[0]["group"]
        names = "<br>".join(
            f"`{cut(k['kernel'], 56)}` ({k['phase']}{', shared' if k['shared'] else ''})" for k in ks[:4]
        )
        if p.get("parts"):
            names += f"<br>+ {len(p['parts'])} kernels of the op"
        shape = "unknown"
        if g:
            dims = [d for d in g["dims"] or [] if d][:4]
            shape = (
                (g["op"] or "(no op, no dims)")
                + (f" {json.dumps(dims)}" if dims else "")
                + f", {g['stage']} bs{g['bs']}"
            )
            shape += "".join(
                f", {k.split(':', 1)[1]} {v}"
                for k, v in (p["facts"] or {}).items()
                if k.startswith("dtype:") and v
            )
            shape += f", rows {p['rows']}" if p["rows"] else ""
        share = f"{p['share']:.2%}" + (
            f" + shared kernels ≤{p['share_shared']:.2%}" if p["share_shared"] else ""
        )
        share += f" + op's other kernels {p['share_parts']:.2%}" if p.get("share_parts") else ""
        calls = "<br>".join(
            "-" if k["calls_per_step"] is None else f"{k['calls_per_step']:.1f}" for k in ks[:4]
        )
        if p["status"] in ("add_rows", "covered"):
            cov = f"{p['contract']} `{cut(p['variant'][0], 50)}`: missing rows {p['missing_rows'] or 'none'}"
        else:
            cov = cut(p["why"] or "-", 200)
        ev = (
            [
                f"trace: {g['stage']} bs{g['bs']} x{g['launches']}"
                + (f", `{cut(g['site'], 60)}`" if g["site"] else "")
            ]
            if g
            else []
        )
        ev += [f"fk_calls: {p['calls_doc']}"] if p.get("calls_doc") else []
        ev += (
            [f"schemas: {len(p['schema_files'])} under `{cut(p['schema_files'][0].split('/impls/')[0], 50)}`"]
            if p.get("schema_files")
            else []
        )
        out.append(
            f"| {i} | {LABEL[p['status']]} | {names} | {shape} | {share} | {calls} | {cov} | {'<br>'.join(ev)} |"
        )
    gone = [p for p in plist if p["status"] == "no_data"]
    if gone:
        out += [
            "",
            f"No data ({len(gone)} kernels, {sum(p['share'] + p['share_shared'] for p in gone):.2%} of all, "
            "not launched in the shape pass): "
            + "; ".join(f"`{cut(p['kernels'][0]['kernel'], 50)}`" for p in gone),
        ]
    return "\n".join(out) + "\n"


def run(
    census: Path,
    traces: list[str],
    calls_dirs: list[str],
    aklr: Path,
    out: Path,
    cover: float,
    notes: list[str],
) -> int:
    out.mkdir(parents=True, exist_ok=True)
    hot = shapes.hot(json.loads(census.read_text()), traces, cover)
    schemas = coverage.schemas(aklr)
    plist = problems(hot, load_calls(calls_dirs), schemas)
    (out / "hot.json").write_text(json.dumps(hot, indent=1))
    (out / "problems.json").write_text(json.dumps({"notes": notes, "problems": plist}, indent=1))
    (out / "problems.md").write_text(render(notes, plist))
    counts = defaultdict(int)
    for p in plist:
        counts[p["status"]] += 1
    print(
        f"{out / 'problems.md'}: {sum(len(v) for v in hot.values())} hot kernels, {len(schemas)} schemas -> "
        f"{len(plist)} entries {dict(counts)}"
    )
    return 0

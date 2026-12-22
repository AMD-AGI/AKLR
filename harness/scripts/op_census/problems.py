# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Candidate AKLR problems from one served point: its timing census, a shape pass and an AKLR checkout.

Each hot kernel's launch groups (shapes.hot) are read one at a time, by the rule of the op that launched the group
(RULES: a library's op, read by its own signature). A rule states the op's computation in a contract's terms: its
operands, each a shape of named dims (operands that share a dim name share that dim), with the dtype and the layout the
trace shows, and the steps before the op that a contract may take in with it (the router before a MoE's experts, the
activation's quantization before a MoE on a quantized input). Every schema of the checkout is a candidate. It fits where
the operands bind to its inputs and outputs one to one, ranks equal, each dim name to one of its axes and no two names
to one axis, and every tensor input of it is bound; it matches where the values the trace shows agree as well:
constants, dtypes, layouts, attrs. What the trace does not show is never assumed: it is listed with the problem
(unverified) and, where it is what tells the candidates apart, the problem waits for it (missing).

  add_rows        one variant matches and does not measure a workload the point runs (on all its var axes)
  covered         one variant matches and measures every workload the point runs
  new_variant     no schema matches and one contract's schemas fit: a new definition, written by hand
  needs_evidence  the candidates differ in what the trace does not show (missing), or a match rests on a step the
                  trace has no call of (the router): every candidate is kept, none measured for another
  ambiguous       several contracts or variants match (or fit) and nothing a trace shows tells them apart: by hand
  no_contract     no schema of the checkout fits the op's signature
  no_rule         no rule reads the op, or its dims
  manual          launched with no op around it (no dims): confirmed by hand from its call site
  no_data         not launched in the shape pass: no shape, nothing filled in
  not_a_problem   pure communication

A kernel that runs several shapes (one GEMM kernel serving two projections) gives an entry a group, and its share is
given whole beside each of its problems as an upper bound, never split by guess. The groups on a MoE op's path (router
GEMM, top-k, sorting, by op or call site) join its problem where that problem's contract takes the router in.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import coverage, shapes

TORCH_DTYPES = {
    "float": "float32",
    "double": "float64",
    "int": "int32",
    "long int": "int64",
    "short int": "int16",
    "signed char": "int8",
    "unsigned char": "uint8",
    "c10::Half": "float16",
    "c10::BFloat16": "bfloat16",
    "c10::Float8_e8m0fnu": "float8_e8m0",
}
QUANTIZED = re.compile(r"^(float8|float4|int8|uint8|int4)")


def dtype(types: list | None, i: int) -> str | None:
    """The i-th input's dtype by the schemas' names, or None (a scalar, a list, none, or a dtype with no such name)."""
    v = (types[i] if types and i < len(types) else "") or ""
    if v in TORCH_DTYPES:
        return TORCH_DTYPES[v]
    if v.startswith("c10::Float8_"):
        return "float8_" + v.removeprefix("c10::Float8_")
    return v if re.fullmatch(r"[a-z][a-z0-9_]*", v) else None


def shape(g: dict, i: int) -> list[int] | None:
    """The i-th input's dims, or None (a scalar, a list of tensors, none)."""
    d = g["dims"] or []
    v = d[i] if i < len(d) else None
    return list(v) if v and all(isinstance(x, int) for x in v) else None


def concrete(g: dict, i: int) -> int | None:
    """The i-th input's value where the trace records an integer for it."""
    c = g.get("concrete") or []
    v = c[i] if i < len(c) else ""
    return int(v) if isinstance(v, str) and re.fullmatch(r"-?\d+", v) else None


def stored(dims: list | None, strides: list | None) -> str | None:
    """A tensor's layout by its strides: row_major, column_major (2-D), or None (no strides, or a dim of 1, whose
    stride tells nothing)."""
    if not dims or not strides or len(dims) != len(strides) or len(dims) < 2 or min(dims) < 2:
        return None
    if list(strides) == [math.prod(dims[i + 1 :]) for i in range(len(dims))]:
        return "row_major"
    return "column_major" if len(dims) == 2 and list(strides) == [1, dims[0]] else None


def number(g: dict, i: int) -> float | None:
    """The i-th input's value where the trace records a finite number for it."""
    c = g.get("concrete") or []
    try:
        v = float(c[i])
    except (IndexError, TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def major(g: dict, i: int) -> str | None:
    """The i-th input's layout by its strides (stored)."""
    s = g.get("strides") or []
    return stored(shape(g, i), s[i] if i < len(s) else None)


def given(calls: dict, function: str, dims: list[int]) -> list[dict]:
    """The one tensor of `dims` each recorded call of `function` was given (its calls that were given none, or
    several, tell nothing of it): a weight, the same tensor whatever the call's rows."""
    out = []
    for c in (c for at in calls.get(function, {}).values() for c in at):
        found = [v for v in c["args"].values() if isinstance(v, dict) and v.get("shape") == dims]
        out += found if len(found) == 1 else []
    return out


def agreed(values: list):
    """The one value all of them are, or None."""
    return values[0] if values and all(v == values[0] for v in values) else None


def weight_layout(docs: list[dict]) -> str | None:
    """A weight's layout from its recorded arguments: strides alone do not tell a preshuffled weight from a plain one
    (shuffling keeps them), the mark its owner sets on the tensor does. A record without attrs shows no mark."""
    if not docs or any("attrs" not in d for d in docs):
        return None
    shuffled = agreed([d["attrs"].get("is_shuffled", False) for d in docs])
    if shuffled is True:
        return "preshuffle"
    packed = agreed([stored(d["shape"], d.get("stride")) for d in docs]) == "row_major"
    return "plain" if shuffled is False and packed else None


def operand(role, io, names, values=None, dtype=None, layout=None, optional=False, evidence=True) -> dict:
    """An operand of a call: a name a dim, or a tuple of the names a dim may take where the trace does not tell;
    `values` the dims' values where shown. An optional operand binds where a schema has a place for it; one of no
    evidence stands for an operand the trace has no call of."""
    values = values or [None] * len(names)
    return {
        "role": role,
        "io": io,
        "shapes": [[(n if isinstance(n, tuple) else (n,), v) for n, v in zip(names, values)]],
        "dtype": dtype,
        "layout": layout,
        "optional": optional,
        "evidence": evidence,
    }


def scale_of(role: str, base: dict, values=None, dtype=None, layout=None) -> dict:
    """A scale indexed like `base`: a dim is base's where their values agree, else base's in blocks, and may be
    either where a value is not shown."""
    names = []
    for i, ((n, *_), bv) in enumerate(base["shapes"][0]):
        v = values[i] if values else None
        names.append((n, f"{n}_blocks") if v is None or bv is None else n if v == bv else f"{n}_blocks")
    return operand(role, "in", names, values, dtype, layout)


def call(rows: str, operands: list[dict], steps=(), takes=(), attrs=None, scalars=None) -> dict:
    """An op's computation: its operands (its rows the dim `rows`), the attrs its signature and arguments fix and the
    scalars it was given (both by the contracts' names) and the steps a contract may take in before it,
    each the operands it drops, those it adds, its attrs, the attrs it must show where a schema fixes them (needs)
    and the calls it was read from. `takes`: the launches of other ops that are those steps, each a step's name, the
    family of the op's rule and the facts its call has."""
    return {
        "rows": rows,
        "operands": operands,
        "steps": list(steps),
        "takes": list(takes),
        "attrs": attrs or {},
        "scalars": {k: v for k, v in (scalars or {}).items() if v is not None},
    }


ALIASES = {"top_k": "topk"}  # a router argument's name -> the attr it is
# the functions whose recorded calls show a MoE's weights as Python holds them (their marks, which no trace shows)
EXPERTS, ROUTER_GEMM = "fused_moe", "aiter_dsv3_router_gemm"


def routed_topk(kernel: int | None, called: set, shared: int | None) -> tuple[int | None, str]:
    """The routed experts a token, from the kernel's top-k (which counts the shared experts fused into its slots) and
    the router calls' (each may or may not count them): the one count all of them fit, and why there is none where
    they fit none."""
    if shared is None:  # the router's width not shown: which count is routed is not either
        return None, ""
    fits = ([{kernel - shared}] if kernel is not None else []) + [{v, v - shared} for v in sorted(called)]
    both = set.intersection(*fits) if fits else set()
    if len(both) == 1:
        return both.pop(), ""
    if fits and not both:
        return (
            None,
            f"top-k: the kernel's {kernel} ({shared} shared) and the router's {sorted(called)} fit no one count",
        )
    return None, ""


def router(calls: dict, rows: int, model_dim: int, experts: int, kernel_topk: int | None) -> dict:
    """The routing a MoE's contract may take in before its experts: the router [routed, model_dim], its score bias and
    its args (any of them an attr of the same name, top_k the attr topk), from the fk-calls of select_experts at the
    call's rows (and model dim, where recorded). A value no call records is not shown; one the calls record two ways
    is disputed: a schema that fixes it waits for it (needs). The routed experts a token (topk) must be shown where a
    schema fixes it (routed_topk): the expert slots beyond the router's width are shared experts fused into the
    kernel's top-k."""
    recorded = calls.get("select_experts", {})
    at = [
        c
        for c in recorded.get(rows, [])
        if (c["args"].get("hidden_states") or {}).get("shape", [rows, model_dim]) == [rows, model_dim]
    ]
    seen = defaultdict(set)  # the values the calls record, a field each
    for c in at:
        a = {k.split(".")[-1]: v for k, v in c["args"].items()}
        logits = (a.get("router_logits") or {}).get("shape") or [None, None]
        bias = [v for k, v in a.items() if k.endswith("correction_bias")]
        seen["routed"].add(logits[1])
        seen["bias"].add(
            None if not bias else False if bias[0] is None else bias[0].get("dtype")
        )  # False: none
        for k, v in a.items():
            if isinstance(v, (bool, int, float, str)):
                seen[f"attr:{ALIASES.get(k, k)}"].add(v)
    seen = {k: v - {None} for k, v in seen.items()}
    known = {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}
    disputed = {k for k, v in seen.items() if len(v) > 1}
    routed, bias = known.get("routed"), known.get("bias")
    shared = experts - routed if routed is not None and experts >= routed else None
    topk, why = routed_topk(kernel_topk, seen.get("attr:topk", set()), shared)
    weight = given(calls, ROUTER_GEMM, [routed, model_dim]) if routed is not None else []
    ops = [
        operand(
            "router_weight",
            "in",
            ["routed", "model_dim"],
            [routed, model_dim],
            agreed([w.get("dtype") for w in weight]),
            weight_layout(weight),
            evidence=routed is not None,
        )
    ]
    if bias is None:  # not recorded, or recorded two ways: it may be there
        ops.append(operand("bias", "in", ["routed"], [routed], optional=True, evidence=False))
    elif bias:
        ops.append(operand("bias", "in", ["routed"], [routed], bias))
    if not at:
        note = f"no select_experts call at rows {rows}" + (
            f" (recorded at rows {sorted(recorded)})" if recorded else ""
        )
    else:
        two = sorted(k for k in disputed if not k.startswith("attr:"))
        note = f"select_experts calls at rows {rows} record {', '.join(two)} two ways" if two else ""
    attrs = {k.split(":", 1)[1]: v for k, v in known.items() if k.startswith("attr:") and k != "attr:topk"}
    hidden = [h for c in at if (h := c["args"].get("hidden_states"))]
    return {
        "name": "routing",
        "hidden": {
            "dtype": agreed([h.get("dtype") for h in hidden]),
            "layout": agreed([stored(h.get("shape"), h.get("stride")) for h in hidden]),
        },
        "drop": {"topk_ids", "topk_weights"},
        "add": ops,
        "attrs": attrs | ({"topk": topk} if topk is not None else {}),
        "needs": {"topk"} | {k.split(":", 1)[1] for k in disputed if k.startswith("attr:")},
        "routed": routed,
        "docs": [c["_doc"] for c in at],
        "note": "; ".join(x for x in (note, why) if x),
    }


def moe(g: dict, calls: dict) -> dict | None:
    """aiter's fused MoE (out, input, w1 [E, G, D], w2 [E, D, I], the routing sorted by expert, topk, then the input's
    and the weights' scales): the experts of a routing done before it, on an input quantized before it where the input
    is narrower than out. Its scaled forms (all but fmoe) take both weights' scales."""
    o, x, w1, w2 = (shape(g, i) for i in range(4))
    if not (
        o
        and len(o) == 2
        and w1
        and w2
        and len(w1) == len(w2) == 3
        and w1[0] == w2[0]
        and w1[2] == w2[1] == o[1]
    ):
        return None
    t, d = o
    types = g["types"]
    x_dtype = dtype(types, 1) if x == o else None
    held = [weight_layout(given(calls, EXPERTS, w)) for w in (w1, w2)]
    out = operand("out", "out", ["tokens", "model_dim"], o, dtype(types, 0), major(g, 0))
    x_op = operand("x", "in", ["tokens", "model_dim"], o, x_dtype, major(g, 1) if x == o else None)
    w1_op = operand("w1", "in", ["experts", "gate_up", "model_dim"], w1, dtype(types, 2), held[0])
    w2_op = operand("w2", "in", ["experts", "model_dim", "inter"], w2, dtype(types, 3), held[1])
    topk = concrete(g, 8)
    ops = [
        out,
        x_op,
        w1_op,
        w2_op,
        operand("topk_ids", "in", ["tokens", "topk"], [t, topk]),
        operand("topk_weights", "in", ["tokens", "topk"], [t, topk]),
    ]
    later = [i for i in range(9, len(g["dims"] or [])) if shape(g, i)]
    act = [i for i in later if len(shape(g, i)) == 2 and shape(g, i)[0] == t][:1]
    ops += [scale_of("x_scale", x_op, shape(g, i), dtype(types, i), major(g, i)) for i in act]
    weights = [i for i in later if len(shape(g, i)) == 3 and shape(g, i)[0] == w1[0]][:2]
    if len(weights) == 2:
        ops += [
            scale_of(role, w, shape(g, i), dtype(types, i), major(g, i))
            for role, w, i in zip(("w1_scale", "w2_scale"), (w1_op, w2_op), weights)
        ]
    elif g["op"] != "aiter::fmoe":
        ops += [scale_of("w1_scale", w1_op), scale_of("w2_scale", w2_op)]
    routing = router(calls, t, d, w1[0], topk)
    steps, takes = [routing], []
    # its steps' calls: the router, a GEMM of the call's rows, K its model dim and N the router's width, A the input's
    # dtype and B the router's; the input's quantization, a quant of the call's rows and model dim to the input's
    # dtype, in its scale's groups, from the input's dtype
    if routing["routed"] is not None:
        facts = {"rows": t, "k": d, "n": routing["routed"]}
        dtypes = {"dtype:a": ("hidden", "x"), "dtype:b": ("router_weight",)}
        takes.append(
            {
                "step": "routing",
                "family": "gemm",
                "facts": facts,
                "dtypes": dtypes,
                "weights": {"router_weight"},
            }
        )
    if x_dtype and QUANTIZED.match(x_dtype) and x_dtype != out["dtype"]:
        hidden = operand("hidden", "in", ["tokens", "model_dim"], o, **routing["hidden"])
        steps.append({"name": "activation_quant", "drop": {"x", "x_scale"}, "add": [hidden], "attrs": {}})
        facts = {"rows": t, "hidden": d, "dtype:out": x_dtype} | (
            {"groups": shape(g, act[0])[1]} if act else {}
        )
        takes.append(
            {
                "step": "activation_quant",
                "family": "quant",
                "facts": facts,
                "dtypes": {"dtype:x": ("hidden",)},
            }
        )
    return call("tokens", ops, steps, takes)


# aiter's GEMM entry points by the positions of their arguments, A and B first, as aiter declares them
# (aiter/ops/gemm_op_a8w8.py, gemm_op_a16w16.py, tuned_gemm.py) and AKLR's routes read them
# (aklr/plugins/aiter/provider/gemm/selector.py): A's and B's scales, out, bias, the output dtype (a scalar), B
# preshuffled (by the entry, or by a bool argument), the activation scale's storage where the entry fixes it (a
# preshuffled-B blockscale entry reads it column-major, whatever its strides), and the arguments a plain GEMM leaves
# out (a16w16's scales). An entry not here (one fusing an activation, one leaving split-K partials unreduced, one of
# arguments not known here) has no rule.
GEMMS = {
    "gemm_a16w16": {"bias": 2, "dtype": 3, "absent": (4, 5, 6), "out": 7},
    "gemm_a16w16_asm": {"out": 2, "bias": 3, "shuffled": 6},
    "gemm_a8w8": {"scales": (2, 3), "bias": 4, "dtype": 5, "b": "plain"},
    "gemm_a8w8_ck": {"scales": (2, 3), "out": 4, "bias": 5, "b": "plain"},
    "gemm_a8w8_asm": {"scales": (2, 3), "out": 4, "bias": 6, "shuffled": 7},
    "gemm_a8w8_bpreshuffle": {"scales": (2, 3), "bias": 4, "dtype": 5, "b": "preshuffle"},
    "gemm_a8w8_bpreshuffle_ck": {"scales": (2, 3), "out": 4, "b": "preshuffle"},
    "gemm_a8w8_blockscale": {"scales": (2, 3), "dtype": 4, "shuffled": 5},
    "gemm_a8w8_blockscale_ck": {"scales": (2, 3), "out": 4, "b": "plain"},
    "gemm_a8w8_blockscale_bpreshuffle": {
        "scales": (2, 3),
        "dtype": 4,
        "b": "preshuffle",
        "a_scale": "column_major",
    },
    "gemm_a8w8_blockscale_bpreshuffle_ck": {
        "scales": (2, 3),
        "out": 4,
        "b": "preshuffle",
        "a_scale": "column_major",
    },
}
TORCH_SCALARS = {
    5: "float16",
    6: "float32",
    7: "float64",
    15: "bfloat16",
}  # torch's ScalarType, a dtype argument


def flag(g: dict, i: int) -> bool | None:
    """The i-th input's bool where the trace records one."""
    c = g.get("concrete") or []
    return {"True": True, "true": True, "1": True, "False": False, "false": False, "0": False}.get(
        c[i] if i < len(c) else ""
    )


def gemm(g: dict, calls: dict) -> dict | None:
    """aiter's GEMMs (GEMMS): A [m, K] and B [N, K], and each argument its entry point takes, read at its position. A
    scale of one value a row ([m] or [N]) is that scale as [m, 1] or [N, 1]."""
    spec = GEMMS[g["op"].split("::", 1)[1]]
    a, b = shape(g, 0), shape(g, 1)
    if not (a and b and len(a) == len(b) == 2 and a[1] == b[1]) or any(
        shape(g, i) for i in spec.get("absent", ())
    ):
        return None
    m, n = a[0], b[0]
    types = g["types"]
    shuffled = flag(g, spec["shuffled"]) if "shuffled" in spec else None
    a_op = operand("a", "in", ["rows", "k"], a, dtype(types, 0), major(g, 0))
    b_layout = spec.get("b") or {True: "preshuffle", False: "plain"}.get(shuffled)
    b_op = operand("b", "in", ["n", "k"], b, dtype(types, 1), b_layout)
    out = spec.get("out")
    if out is not None and shape(g, out) == [m, n]:
        out_dtype, out_layout = dtype(types, out), major(g, out)
    else:
        out_dtype, out_layout = (
            TORCH_SCALARS.get(concrete(g, spec["dtype"])) if "dtype" in spec else None,
            None,
        )
    ops = [a_op, b_op, operand("out", "out", ["rows", "n"], [m, n], out_dtype, out_layout)]
    for role, base, i in zip(("a_scale", "b_scale"), (a_op, b_op), spec.get("scales", ())):
        values = shape(g, i)
        values = values + [1] if values and len(values) == 1 else values
        ops.append(scale_of(role, base, values, dtype(types, i), spec.get(role) or major(g, i)))
    attrs = {"trans_b": True}  # every entry reads B as [N, K]
    bias = spec.get("bias")
    if bias is None:  # it takes none
        attrs["has_bias"] = False
    elif shape(g, bias) == [n]:
        attrs["has_bias"] = True
        ops.append(operand("bias", "in", ["n"], [n], dtype(types, bias)))
    elif bias < len(types or ()) and not types[bias] and not (g["dims"] or [])[bias]:  # None was passed
        attrs["has_bias"] = False
    a_scale = shape(g, spec["scales"][0]) if "scales" in spec else None
    if a_scale and len(a_scale) == 2 and a_scale[0] == m and a_scale[1] not in (1, m):
        attrs["scale_major_mode"] = "K"  # its blocks along K, [m, blocks]
    return call("rows", ops, attrs=attrs)


def group_quant(g: dict, calls: dict) -> dict | None:
    """aiter's dynamic_per_token_scaled_quant (out, input, scales) on the input viewed a group a row, [rows * hidden /
    group, group] (unviewed, a row is its group): a scale a group, in an order the view does not show."""
    o, x, s = shape(g, 0), shape(g, 1), shape(g, 2)
    if not (o and x and len(o) == len(x) == 2 and x[0] * x[1] == o[0] * o[1] and o[1] % x[1] == 0):
        return None
    rows, hidden = o
    groups = hidden // x[1]
    if s and math.prod(s) != rows * groups:
        return None
    types = g["types"]
    scales = operand("scales", "out", ["rows", "groups"], [rows, groups], dtype(types, 2))
    scales["shapes"].append(scales["shapes"][0][::-1])
    out = operand("out", "out", ["rows", "hidden"], o, dtype(types, 0), major(g, 0))
    # the input is a view a group a row: packed as the view is, it is packed as [rows, hidden]
    view = "row_major" if major(g, 1) == "row_major" else None
    return call("rows", [out, operand("x", "in", ["rows", "hidden"], o, dtype(types, 1), view), scales])


def add_rmsnorm(g: dict, calls: dict) -> dict | None:
    """aiter's add_rmsnorm (out, input, residual_in, residual_out, weight [hidden], epsilon)."""
    o = shape(g, 0)
    if not (o and len(o) == 2 and all(shape(g, i) == o for i in (1, 2, 3)) and shape(g, 4) == o[1:]):
        return None
    roles = (("out", "out"), ("input", "in"), ("residual_in", "in"), ("residual_out", "out"))
    ops = [
        operand(r, io, ["rows", "hidden"], o, dtype(g["types"], i), major(g, i))
        for i, (r, io) in enumerate(roles)
    ]
    weight = operand("weight", "in", ["hidden"], o[1:], dtype(g["types"], 4))
    return call("rows", [*ops, weight], scalars={"epsilon": number(g, 5)})


def topk_transform(g: dict, calls: dict) -> dict | None:
    """sgl_kernel's fast_topk_transform_fused (score [rows, candidates], lengths [rows], the output [rows, topk], the
    page table [seqs, slots], cu_seqlens_q [seqs + 1], and row_starts [rows] for a ragged score)."""
    score, lengths, out, table, starts = (shape(g, i) for i in range(5))
    if not (score and lengths and out and table and starts):
        return None
    if not (len(score) == len(out) == len(table) == 2 and len(lengths) == len(starts) == 1):
        return None
    types = g["types"]
    ops = [
        operand("score", "in", ["rows", "candidates"], score, dtype(types, 0), major(g, 0)),
        operand("lengths", "in", ["rows"], lengths, dtype(types, 1)),
        operand("out", "out", ["rows", "topk"], out, dtype(types, 2), major(g, 2)),
        operand("page_table", "in", ["seqs", "slots"], table, dtype(types, 3), major(g, 3)),
        operand("cu_seqlens", "in", ["starts"], starts, dtype(types, 4)),
    ]
    if shape(g, 5):
        ops.append(operand("row_starts", "in", ["rows"], shape(g, 5), dtype(types, 5)))
    return call("rows", ops)


# (op pattern, family, the rule reading a launch group of that op into its call, or None for dims it does not read)
RULES = [
    (r"^aiter::fmoe", "moe", moe),
    (rf"^aiter::({'|'.join(GEMMS)})$", "gemm", gemm),
    (r"^aiter::dynamic_per_token_scaled_quant$", "quant", group_quant),
    (r"^aiter::add_rmsnorm$", "norm", add_rmsnorm),
    (r"^sgl_kernel::fast_topk_transform_fused$", "topk", topk_transform),
]
COMM = re.compile(
    r"record_param_comms|all_gather|all_reduce|reduce_scatter|all_to_all|allgather|allreduce|nccl", re.I
)
FUSED_COMM = re.compile(r"fused_allreduce|allreduce_fusion", re.I)
# The words of a communication op's name that tell how its collective is called (placement, registration, the
# tensors' form, the algorithm), not work besides it
WAYS = set("reg custom in into out inplace outplace place tensor tensors base single".split())
WAYS |= set("coalesced async sync start wait op ops default one two shot stage".split())
MOE_PATH = re.compile(
    r"layers/(fused_)?moe/|router_gemm|moe_sorting|grouped_topk|fused_append_shared|_moe_", re.I
)


def layout_fits(call: str | None, kind: str | None) -> bool | None:
    """Whether a call's layout (None: not shown) fits a schema operand's (None: plain). Rows contiguous fit a plain
    or a preshuffled operand (preshuffling keeps them), not a column-major one; another kind is not shown by them."""
    if call is None:
        return None
    if call == "row_major":
        return True if kind in (None, "preshuffle") else False if kind == "column_major" else None
    return kind == (None if call == "plain" else call)


def _ops_key(ops: list[dict]) -> str:
    return json.dumps(
        [[o["role"], o["io"], [[n for n, _ in s] for s in o["shapes"]], o["optional"]] for o in ops]
    )


def _slots_key(record: dict) -> str:
    return json.dumps([[o["io"], o["shape"], o["optional"]] for o in record["operands"]])


@functools.lru_cache(maxsize=None)
def bindings(ops_key: str, slots_key: str) -> tuple:
    """Every way a call's operands bind to a schema's (see the head): (role -> (operand, shape), name -> axis or
    literal) each."""
    ops, slots = json.loads(ops_key), json.loads(slots_key)
    need = {j for j, (io, sh, optional) in enumerate(slots) if io == "in" and sh and not optional}
    ranks = Counter((sio, len(sh)) for sio, sh, _ in slots if sh)
    for (io, rank), n in Counter((io, len(alts[0])) for _, io, alts, optional in ops if not optional).items():
        if n > (ranks[(io, rank)] if io else ranks[("in", rank)] + ranks[("out", rank)]):
            return ()
    out = []

    def unify(dims, shape, names):
        if not dims:
            yield names
            return
        for n in dims[0]:
            if n in names:
                if names[n] == shape[0]:
                    yield from unify(dims[1:], shape[1:], names)
            elif isinstance(shape[0], int) or shape[0] not in names.values():
                yield from unify(dims[1:], shape[1:], {**names, n: shape[0]})

    def go(i, used, names):
        taken = {j for j, _ in used.values()}
        if len(need - taken) > len(ops) - i:
            return
        if i == len(ops):
            out.append((tuple(sorted(used.items())), tuple(sorted(names.items()))))
            return
        role, io, alts, optional = ops[i]
        if optional:
            go(i + 1, used, names)
        for j, (sio, sh, _) in enumerate(slots):
            if j in taken or not sh or (io and io != sio):
                continue
            for a, dims in enumerate(alts):
                if len(dims) == len(sh):
                    for new in unify(dims, sh, names):
                        go(i + 1, {**used, role: (j, a)}, new)

    go(0, {}, {})
    return tuple(out)


def evaluate(
    ops: list[dict], attrs: dict, needs: set, record: dict, used: tuple, names: tuple
) -> dict | None:
    """One binding's values: what disagrees (conflicts), what the trace does not show with the schema's value for it
    (facts), the workload (None where a var axis is not shown), and what the match may not rest on unshown: the facts
    of operands of no evidence, and the attrs a step needs where the schema fixes them (unshown)."""
    by, names = {o["role"]: o for o in ops}, dict(names)
    value, unshown = {}, []
    for role, (j, a) in used:
        o = by[role]
        for (alts, v), e in zip(o["shapes"][a], record["operands"][j]["shape"]):
            n = next(x for x in alts if names.get(x) == e)
            if v is not None and value.setdefault(n, v) != v:
                return None
            if not o["evidence"] and v is None:
                unshown.append(f"dim:{n}")
    conflicts, facts = {}, {}
    axis = {e: n for n, e in names.items() if isinstance(e, str)}
    for n, e in names.items():
        v = value.get(n)
        if isinstance(e, int):
            if v is None:
                facts[f"dim:{n}"] = e
            elif v != e:
                return None
        elif e in record["const"]:
            c = record["const"][e]
            if v is None:
                facts[f"dim:{n}"] = c
            elif v != c:
                conflicts[f"dim:{n}"] = [v, c]
    facts |= {f"axis:{a}": c for a, c in record["const"].items() if a not in axis}
    for role, (j, _) in used:
        o, s = by[role], record["operands"][j]
        if o["dtype"] is None:
            facts[f"dtype:{role}"] = s["dtype"]
        elif o["dtype"] != s["dtype"]:
            conflicts[f"dtype:{role}"] = [o["dtype"], s["dtype"]]
        fit = layout_fits(o["layout"], s["layout"])
        if fit is None:
            if s["layout"] or len(s["shape"]) > 1:  # a plain vector has no layout to show
                facts[f"layout:{role}"] = s["layout"] or "plain"
        elif not fit:
            conflicts[f"layout:{role}"] = [o["layout"], s["layout"] or "plain"]
        if len(o["shapes"]) > 1:
            facts[f"order:{role}"] = s["shape"]
        if not o["evidence"]:
            unshown += [f"dtype:{role}"] if o["dtype"] is None else []
    for k, v in record["attrs"].items():
        if k not in attrs:
            facts[f"attr:{k}"] = v
            unshown += [f"attr:{k}"] if k in needs else []
        elif attrs[k] != v:
            conflicts[f"attr:{k}"] = [attrs[k], v]
    bound = dict(used)
    facts |= {f"has:{o['role']}": o["role"] in bound for o in ops if o["optional"]}
    unshown += [f"has:{o['role']}" for o in ops if o["optional"] and not o["evidence"]]
    load = {a: value.get(axis.get(a)) for a in record["var"]}
    open_axes = [f"dim:{axis[a]}" if a in axis else f"axis:{a}" for a, v in load.items() if v is None]
    return {
        "record": record,
        "conflicts": conflicts,
        "facts": facts,
        "workload": None if open_axes else load,
        "open": open_axes,
        "unshown": sorted(set(unshown)),
    }


def readings(c: dict, cover: list[dict], slots: list[str]) -> list[dict]:
    """Every binding of the call to every schema, with each set of the steps before the op a contract may take in."""
    out, seen = [], set()
    for k in range(len(c["steps"]) + 1):
        for steps in itertools.combinations(c["steps"], k):
            drop = set().union(*(s["drop"] for s in steps))
            ops = [o for o in c["operands"] if o["role"] not in drop] + [o for s in steps for o in s["add"]]
            attrs = c["attrs"] | {a: v for s in steps for a, v in s["attrs"].items()}
            needs = set().union(*(s.get("needs", ()) for s in steps))
            key = _ops_key(ops)
            for r, sk in zip(cover, slots):
                for used, names in bindings(key, sk):
                    x = evaluate(ops, attrs, needs, r, used, names)
                    tag = x and json.dumps(
                        [r["file"], [s["name"] for s in steps], x["conflicts"], x["facts"], x["workload"]],
                        sort_keys=True,
                    )
                    if x and tag not in seen:
                        seen.add(tag)
                        out.append(x | {"steps": steps})
    return out


def separating(cands: list[dict]) -> list[str]:
    """The facts every candidate has a value for and two of them disagree on."""
    keys = set.intersection(*(set(x["facts"]) for x in cands))
    return sorted(
        k
        for k in keys
        if any(not (a["facts"][k] & b["facts"][k]) for a, b in itertools.combinations(cands, 2))
    )


def candidates(rs: list[dict], by_variant: bool) -> list[dict]:
    """Readings grouped into candidates, a variant (or a contract) and the steps it takes in each, with the values of
    each fact over them."""
    out = {}
    for x in rs:
        r = x["record"]
        scope = "+".join(s["name"] for s in x["steps"]) or "op"
        key = (r["contract"], r["name"] if by_variant else None, scope)
        c = out.setdefault(
            key,
            {
                "contract": r["contract"],
                "variant": key[1],
                "scope": scope,
                "records": [],
                "facts": defaultdict(set),
                "workloads": set(),
                "open": set(),
                "unshown": set(),
                "docs": set(),
                "notes": set(),
            },
        )
        c["records"].append(r)
        for k, v in x["facts"].items():
            c["facts"][k].add(json.dumps(v))
        c["workloads"].add(json.dumps(x["workload"], sort_keys=True))
        c["open"] |= set(x["open"])
        c["unshown"] |= set(x["unshown"])
        for s in x["steps"]:
            c["docs"] |= set(s.get("docs", ()))
            c["notes"] |= {s["note"]} if s.get("note") else set()
    return [out[k] for k in sorted(out, key=lambda k: (k[0], k[1] or "", k[2]))]


def assess(c: dict, cover: list[dict], slots: list[str]) -> dict:
    """The call against the checkout: its status (hit, new_variant, needs_evidence, ambiguous, no_contract) and the
    candidates it rests on."""
    rs = readings(c, cover, slots)
    hits = [x for x in rs if not x["conflicts"]]
    if not rs:
        return {"status": "no_contract", "why": "no schema fits its signature", "cands": [], "missing": []}
    # no schema matches: the contracts whose schemas fit, the nearest first: those of the call's shapes that differ in
    # attrs only, else in constants and attrs only, else all
    tiers = [
        [x for x in rs if all(k.startswith(kinds) for k in x["conflicts"])]
        for kinds in ("attr:", ("dim:", "attr:"))
    ]
    near = hits or next((t for t in tiers if t), rs)
    cands = candidates(near, bool(hits))
    missing = sorted(set().union(*(x["unshown"] for x in cands)))
    if len(cands) > 1:
        missing = sorted(set(missing) | set(separating(cands)))
    if len(cands) == 1 and hits and not missing and cands[0]["open"]:
        missing = sorted(cands[0]["open"])
    notes = sorted(set().union(*(x["notes"] for x in cands)))
    if missing:
        status = "needs_evidence"
        why = "the candidates rest on what the trace does not show: " + ", ".join(missing)
    elif len(cands) > 1 or (hits and len(cands[0]["workloads"]) > 1):
        status = "ambiguous"
        why = (
            f"{len(cands)} candidates {'match' if hits else 'fit'}, nothing a trace shows tells them apart"
            if len(cands) > 1
            else "the call binds to the variant in more than one way"
        )
    elif hits:
        status, why = "hit", None
    else:
        status = "new_variant"
        differ = sorted({k for x in near for k in x["conflicts"]})
        why = (
            f"{len(cands[0]['records'])} schemas of its contract fit its signature, none its values of "
            + ", ".join(differ)
        )
    if notes:
        why = (why + "; " if why else "") + "; ".join(notes)
    return {"status": status, "why": why, "cands": cands, "missing": missing}


def summary(c: dict) -> dict:
    """The call's facts as the trace shows them: each dim's value, each operand's dtype and layout."""
    out = {}
    for o in c["operands"]:
        for alts, v in o["shapes"][0]:
            if v is not None and len(alts) == 1:
                out.setdefault(alts[0], v)
        out |= {f"{k}:{o['role']}": o[k] for k in ("dtype", "layout") if o[k]}
    return out


def listing(x: dict, missing: list[str]) -> dict:
    """A candidate as a problem lists it: its values of the missing facts and, a variant, whether it measures each
    workload of the call (its own measurements only)."""
    out = {
        "contract": x["contract"],
        "variant": x["variant"],
        "scope": x["scope"],
        "schemas": len(x["records"]),
        "facts": {k: sorted(json.loads(v) for v in vs) for k, vs in x["facts"].items() if k in missing},
    }
    if x["variant"]:
        have = coverage.measured(x["records"])
        loads = [json.loads(w) for w in sorted(x["workloads"]) if w != "null"]
        out["workloads"] = [[w, coverage.workload(x["records"][0], w) in have] for w in loads]
    return out


def entry(status: str, family: str, g: dict | None, why: str | None = None, **more) -> dict:
    return {"status": status, "family": family, "group": g, "why": why} | more


def classify_group(g: dict, calls: dict, cover: list[dict], slots: list[str]) -> dict:
    """One launch group (an op and its dims) by the rule of its op."""
    for pat, family, read in RULES:
        if not re.search(pat, g["op"]):
            continue
        c = read(g, calls)
        if c is None:
            return entry("no_rule", family, g, "the rule of its op does not read its dims")
        a = assess(c, cover, slots)
        facts = summary(c)
        rows = facts[c["rows"]]
        signature = json.dumps({k: v for k, v in facts.items() if k != c["rows"]}, sort_keys=True)
        e = entry(a["status"], family, g, a["why"], facts=facts, rows=[rows], missing=a["missing"])
        cands = a["cands"]
        if c["takes"]:  # its steps, and the dtypes its one candidate fixes for its operands
            fixed = cands[0]["facts"].items() if len(cands) == 1 else ()
            e["takes"] = c["takes"]
            e["dtypes"] = {k: {json.loads(v) for v in vs} for k, vs in fixed if k.startswith("dtype:")}
            # an operand of a step whose dtype a recorded call shows is not left for the candidate to fix
            e["dtypes"] |= {
                f"dtype:{o['role']}": {o["dtype"]} for s in c["steps"] for o in s["add"] if o["dtype"]
            }
        if a["status"] == "hit":
            x = cands[0]
            have = coverage.measured(x["records"])
            load = json.loads(next(iter(x["workloads"])))
            work = coverage.workload(x["records"][0], load)
            return e | {
                "contract": x["contract"],
                "variant": [x["variant"]],
                "scope": x["scope"],
                "schema_files": sorted(r["file"] for r in x["records"]),
                "unverified": {k: json.loads(min(v)) for k, v in sorted(x["facts"].items())},
                "workloads": [[rows, load, work in have]],
                "scalars": c["scalars"],
                "calls_doc": ", ".join(sorted(x["docs"])) or None,
                "key": ("hit", x["contract"], x["variant"], x["scope"]),
            }
        contracts, scopes = {x["contract"] for x in cands}, {x["scope"] for x in cands}
        e |= {  # the contract and the steps it takes in, where every candidate has the same
            "contract": min(contracts) if len(contracts) == 1 else None,
            "scope": min(scopes) if len(scopes) == 1 else None,
            "candidates": [listing(x, a["missing"]) for x in cands],
            "calls_doc": ", ".join(sorted(set().union(*(x["docs"] for x in cands)))) or None,
        }
        ids = json.dumps([[x["contract"], x["variant"], x["scope"]] for x in cands])
        return e | {"key": (a["status"], family, ids, json.dumps(a["missing"]), signature)}
    return entry("no_rule", "other", g, "no rule reads its op")


def pure(op: str) -> bool:
    """Whether a communication op's name names its collective and how it is called only (WAYS): any other word may
    be work fused in, which is not known to be none."""
    return all(w in WAYS for w in re.findall(r"[a-z]+", COMM.sub(" ", op.split("::")[-1].lower())))


def classify(k: dict, calls: dict, cover: list[dict], slots: list[str]) -> list[dict]:
    """A hot kernel's entries, one a launch group by its op: a communication op's group, or a communication kernel's
    with no op, is communication; where its op names more than its collective (pure), or its kernel or call site a
    fusion, it is left by hand."""
    gs, comm = k["shapes"], k["op_class"] == "communication"
    if not gs:  # communication its name fuses with compute stays, as any kernel the shape pass did not launch
        if comm and not FUSED_COMM.search(k["name"]):
            return [entry("not_a_problem", "comm", None, "pure communication", key=("not_a_problem",))]
        why = "not launched in the shape pass"
        return [entry("no_data", k["op_class"], None, why, key=("no_data", k["name"]))]
    out = []
    for g in gs:
        if COMM.search(g["op"] or "") or (comm and not g["op"]):
            if not pure(g["op"] or "") or FUSED_COMM.search(k["name"] + " " + (g["site_chain"] or "")):
                why = "communication with other work in its op, or fused: no rule reads it"
                e = entry("no_rule", "fused_comm", g, why, key=("no_rule", g["op"], k["name"]))
            else:
                e = entry("not_a_problem", "comm", g, "pure communication", key=("not_a_problem",))
        elif not g["op"]:
            why = "launched with no op around it, so no dims: by hand from its call sites"
            e = entry("manual", k["op_class"], g, why, key=("manual", k["name"]))
        else:
            e = classify_group(g, calls, cover, slots)
            e.setdefault("key", (e["status"], g["op"], k["name"]))
        # on a MoE op's path (by op or call site): it may be a step of a MoE call (problems: step_of)
        e["moe_path"] = (
            bool(g["op"])
            and e["family"] not in ("comm", "fused_comm", "moe")
            and bool(MOE_PATH.search((g["site_chain"] or "") + " " + g["op"]))
        )
        out.append(e)
    return out


def step_of(e: dict, phase: str, m: dict, m_phase: str) -> str | None:
    """The step of the MoE call `m` that the launch `e` is: of an op the MoE's contract takes in (m's takes: the rule's
    family and every fact of its call), in the same phase, stage and batch, and with each operand's dtype one the
    MoE's candidate fixes for it (or the MoE's call shows) where both are known; or None."""
    g, h = e["group"], m["group"]
    if (phase, g["stage"], g["bs"]) != (m_phase, h["stage"], h["bs"]):
        return None
    facts = e.get("facts") or {}

    def known(role: str) -> set:
        return m["dtypes"].get(f"dtype:{role}") or {(m.get("facts") or {}).get(f"dtype:{role}")} - {None}

    def fits(t: dict) -> bool:
        if t["family"] != e["family"] or any(facts.get(f) != v for f, v in t["facts"].items()):
            return False
        for f, roles in t["dtypes"].items():
            dtypes = next((known(r) for r in roles if known(r)), set())
            if facts.get(f) and dtypes and facts[f] not in dtypes:
                return False
        return True

    return next((t["step"] for t in m["takes"] if fits(t)), None)


def shown_by_parts(m: dict, m_phase: str, parts: list) -> dict[str, bool]:
    """The dtypes the MoE call `m` leaves unverified that the launches of its steps show as its schema fixes them, each
    with whether it is a weight's: one tensor at every row count, so shown for the problem's other calls too."""
    out = {}
    for e, phase, *_ in parts:
        step = step_of(e, phase, m, m_phase)
        for t in m.get("takes") or ():
            if t["step"] != step:
                continue
            for f, roles in t["dtypes"].items():
                for role in roles:
                    want = m["unverified"].get(f"dtype:{role}")
                    if want is not None and (e.get("facts") or {}).get(f) == want:
                        out[f"dtype:{role}"] = role in t.get("weights", ())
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


ORDER = [
    "add_rows",
    "new_variant",
    "needs_evidence",
    "ambiguous",
    "no_contract",
    "no_rule",
    "manual",
    "covered",
    "no_data",
    "not_a_problem",
]


def problems(hot: dict, calls: dict, cover: list[dict]) -> list[dict]:
    """The hot kernels' launch groups judged one at a time, then gathered into problems: one a variant, one a
    signature where no variant is named. A launch on a MoE op's path joins the MoE problem of the one MoE call it is
    a step of (step_of) where that problem's contract takes the step in; else it stays a problem of its own, saying
    why. A kernel that ends in several problems is shared. Kernel, group and schema order play no part."""
    slots = [_slots_key(r) for r in cover]
    entries = []  # (entry, phase, kernel, its problem's key)
    for phase, rows in hot.items():
        for k in rows:
            for e in classify(k, calls, cover, slots):
                own = e["status"] in ("manual", "no_data", "no_rule")
                entries.append((e, phase, k, (*e["key"], phase) if own else e["key"]))
    calls_of = [(e, phase, key) for e, phase, _, key in entries if e.get("takes")]
    placed = []
    for e, phase, k, key in entries:
        if e.get("moe_path"):
            steps = {
                (m_key, step) for m, m_phase, m_key in calls_of if (step := step_of(e, phase, m, m_phase))
            }
            owners = {m_key for m_key, _ in steps}
            if len(owners) == 1 and all(
                m["status"] in ("hit", "new_variant") and step in (m.get("scope") or "").split("+")
                for m, _, m_key in calls_of
                for owner, step in steps
                if m_key == owner
            ):  # a contract that takes the step in serves it: the launch is its problem's
                placed.append((e, phase, k, ("part", owners.pop())))
                continue
            why = (
                f"it is a step of {len(owners)} MoE problems' calls"
                if len(owners) > 1
                else "its MoE problem's contract does not take that step in"
                if owners
                else "it is no step of a MoE call: its op, a dim or its step is not the call's"
            )
            note = f"on a MoE op's path, joins no MoE problem: {why}"
            e, key = e | {"why": (e["why"] + "; " if e["why"] else "") + note}, (*key, "moe_path")
        placed.append((e, phase, k, key))
    ends = defaultdict(set)  # (phase, kernel) -> the problems its launches end in
    for _, phase, k, key in placed:
        ends[(phase, k["name"])].add(key)
    found, parts = defaultdict(list), defaultdict(list)
    for e, phase, k, key in placed:
        x = (e, phase, k, len(ends[(phase, k["name"])]) > 1)
        (parts[key[1]] if key[0] == "part" else found[key]).append(x)
    plist = [problem(sorted(xs, key=rank), sorted(parts.get(key, []), key=rank)) for key, xs in found.items()]
    return sorted(
        plist,
        key=lambda p: (
            ORDER.index(p["status"]),
            -(p["share"] + p["share_shared"]),
            json.dumps([p["kernels"][0]["kernel"], p["rows"], p["facts"], p["why"]], sort_keys=True),
        ),
    )


def rank(x: tuple) -> tuple:
    """An entry's place among those of its problem: its kernel's share first, then its group's launches."""
    e, phase, k, *_ = x
    return (
        -k["share_of_all"],
        -((e["group"] or {}).get("launches") or 0),
        phase,
        k["name"],
        json.dumps(e["group"]),
    )


def problem(xs: list, parts: list) -> dict:
    """A problem from its entries and the launches it takes in (parts), ranked: the first tells it, all give their
    rows, workloads, notes, calls and what they leave unverified; a kernel counts once, its whole share, shared or
    not."""
    e = xs[0][0]
    kernels = {(phase, k["name"]): (x, phase, k, shared) for x, phase, k, shared in reversed(xs)}
    taken = {(phase, k["name"]): (x, phase, k, shared) for x, phase, k, shared in reversed(parts)}
    whys = list(dict.fromkeys(w for x, *_ in xs for w in (x["why"] or "").split("; ") if w))
    loads = {json.dumps(w[1], sort_keys=True): w for x, *_ in xs for w in x.get("workloads") or ()}
    loads = [loads[w] for w in sorted(loads)]
    docs = {d for x, *_ in xs for d in (x.get("calls_doc") or "").split(", ") if d}
    shown = [shown_by_parts(x, phase, parts) if x.get("unverified") else {} for x, phase, *_ in xs]
    weights = {f for own in shown for f, weight in own.items() if weight}
    unverified = {
        k: v
        for (x, *_), own in reversed(list(zip(xs, shown)))
        for k, v in (x.get("unverified") or {}).items()
        if k not in own and k not in weights
    }
    p = {
        "status": e["status"],
        "family": e["family"],
        "contract": e.get("contract"),
        "variant": e.get("variant"),
        "scope": e.get("scope"),
        "schema_files": e.get("schema_files"),
        "facts": e.get("facts"),
        "why": "; ".join(whys) or None,
        "missing": e.get("missing") or [],
        "unverified": dict(sorted(unverified.items())),
        "candidates": candidates_of(xs),
        "calls_doc": ", ".join(sorted(docs)) or None,
        "rows": sorted({r for x, *_ in xs for r in x.get("rows") or ()}),
        "sites": sorted({x["group"]["site"] for x, *_ in xs if x["group"] and x["group"]["site"]}),
        "share": sum(k["share_of_all"] for _, _, k, shared in kernels.values() if not shared),
        "share_shared": sum(k["share_of_all"] for _, _, k, shared in kernels.values() if shared),
        "kernels": [kernel_of(*kernels[x]) for x in sorted(kernels, key=lambda x: rank(kernels[x]))],
        "missing_rows": sorted({r for r, _, have in loads if not have}),
    }
    if p["status"] == "hit":
        p["status"] = "add_rows" if p["missing_rows"] else "covered"
        p["workloads"] = [load for _, load, _ in loads]
        p["missing_workloads"] = [load for _, load, have in loads if not have]
        each = [x.get("scalars") or {} for x, *_ in xs]
        p["scalars"] = {k: sorted({s[k] for s in each}) for k in sorted(each[0]) if all(k in s for s in each)}
    if taken:
        p["parts"] = [kernel_of(*taken[x]) for x in sorted(taken, key=lambda x: rank(taken[x]))]
        p["share_parts"] = sum(x["share_of_all"] for x in p["parts"])
    return p


def candidates_of(xs: list) -> list[dict] | None:
    """The candidates of a problem's entries, one a contract, variant and scope: the values of their missing facts
    and their workloads (each with its own measurement) over all the entries."""
    out = {}
    for x, *_ in xs:
        for c in x.get("candidates") or ():
            m = out.setdefault((c["contract"], c["variant"] or "", c["scope"]), (c, defaultdict(set), {}))
            for k, vs in c["facts"].items():
                m[1][k] |= {json.dumps(v, sort_keys=True) for v in vs}
            m[2].update({json.dumps(w, sort_keys=True): w for w in c.get("workloads") or ()})
    return [
        c
        | {"facts": {k: [json.loads(v) for v in sorted(vs)] for k, vs in sorted(facts.items())}}
        | ({"workloads": [loads[w] for w in sorted(loads)]} if "workloads" in c else {})
        for c, facts, loads in (out[k] for k in sorted(out))
    ] or None


def kernel_of(e: dict, phase: str, k: dict, shared: bool) -> dict:
    return {
        "phase": phase,
        "kernel": k["name"],
        "op_class": k["op_class"],
        "share_of_all": k["share_of_all"],
        "calls_per_step": k.get("calls_per_step"),
        "shared": shared,
        "group": e["group"],
    }


LABEL = {
    "add_rows": "add rows to an existing schema",
    "new_variant": "new variant (by hand)",
    "needs_evidence": "evidence missing (listed)",
    "ambiguous": "several contracts fit (by hand)",
    "no_contract": "new contract and route (by hand)",
    "no_rule": "no rule reads the op (by hand)",
    "manual": "confirm by hand",
    "covered": "covered",
    "no_data": "no data",
    "not_a_problem": "not a problem (pure communication)",
}


def cut(v, n: int) -> str:
    v = str(v)
    return v if len(v) <= n else v[: n - 1] + "…"


REF = r"\b[CVKOS]-[0-9a-f]{8}\b"  # a neutral ref: of a contract, a variant, a kernel, an op, a call site


def ref(kind: str, raw: str) -> str:
    """The neutral ref of an identifier (a contract's, a variant's as `contract name`, a kernel's, an op's, a call
    site): the same in every run, telling nothing of what it names; problems.json's refs give it back."""
    return f"{kind}-{hashlib.sha1(raw.encode()).hexdigest()[:8]}"


def references(plist: list[dict]) -> dict:
    """The identifiers the problems name, by ref: what problems.md names by ref, problems.json gives whole."""
    out = {}
    for p in plist:
        ids = [("C", p["contract"]), *(("V", f"{p['contract']} {v}") for v in p.get("variant") or ())]
        ids += [("S", x) for x in p.get("sites") or ()]
        ids += [x for c in p.get("candidates") or () for x in (("C", c["contract"]), ("V", variant_of(c)))]
        ids += [x for k in p["kernels"] + p.get("parts", []) for x in kernel_ids(k)]
        out |= {ref(kind, raw): raw for kind, raw in ids if raw}
    return dict(sorted(out.items()))


def variant_of(c: dict) -> str | None:
    return f"{c['contract']} {c['variant']}" if c["variant"] else None


def kernel_ids(k: dict) -> list:
    g = k["group"] or {}
    return [("K", k["kernel"]), ("O", g.get("op")), ("S", g.get("site"))]


def coverage_cell(p: dict) -> str:
    if p["status"] in ("add_rows", "covered"):
        variant = ref("V", f"{p['contract']} {p['variant'][0]}")
        out = (
            f"{ref('C', p['contract'])} {variant} ({p['scope']}): missing rows {p['missing_rows'] or 'none'}"
        )
        if p["missing_workloads"] and any(len(w) > 1 for w in p["missing_workloads"]):
            out += f"; missing workloads {json.dumps(p['missing_workloads'])}"
        unverified = ", ".join(f"{k}={json.dumps(v)}" for k, v in p["unverified"].items())
        return out + (f"; unverified: {unverified}" if unverified else "")
    if p["status"] in ("needs_evidence", "ambiguous"):
        names = [
            ref("C", c["contract"])
            + (f" {ref('V', variant_of(c))}" if c["variant"] else "")
            + f" ({c['scope']})"
            for c in p["candidates"]
        ]
        out = f"candidates: {'; '.join(names)}"
        return out + (f"; missing: {', '.join(p['missing'])}" if p["missing"] else "")
    contract = f"{ref('C', p['contract'])}: " if p["contract"] else ""
    return contract + (p["why"] or "-")


def render(notes: list[str], plist: list[dict]) -> str:
    """The problems as a table telling each by its op's family, dims and dtypes, and naming contracts, variants,
    kernels, ops and call sites by ref (problems.json's refs give them back)."""
    out = ["# Candidate problems", "", *[f"- {n}" for n in notes], ""]
    out += [
        "Contracts (C-), variants (V-), kernels (K-), ops (O-) and call sites (S-) are named by ref: problems.json's "
        "`refs` gives each its identifier.",
        "",
        "| # | verdict | hot kernels (phase) | shape and dtype (shape pass) | share of all GPU time | calls a step "
        "| AKLR coverage | evidence |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for i, p in enumerate((p for p in plist if p["status"] != "no_data"), 1):
        ks = p["kernels"]
        g = next((k["group"] for k in ks if k["group"] and k["group"]["dims"]), None) or ks[0]["group"]
        names = "<br>".join(
            f"{ref('K', k['kernel'])} {k['op_class']} ({k['phase']}{', shared' if k['shared'] else ''})"
            for k in ks[:4]
        )
        if p.get("parts"):
            names += f"<br>+ {len(p['parts'])} kernels of the op"
        shape = "unknown"
        if g:
            dims = [d for d in g["dims"] or [] if d][:4]
            shape = (
                (f"{p['family']} op {ref('O', g['op'])}" if g["op"] else "(no op, no dims)")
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
        if p.get("share_parts"):  # a kernel the op shares with other problems gives its whole share: a bound
            bound = "≤" if any(k["shared"] for k in p["parts"]) else ""
            share += f" + op's other kernels {bound}{p['share_parts']:.2%}"
        calls = "<br>".join(
            "-" if k["calls_per_step"] is None else f"{k['calls_per_step']:.1f}" for k in ks[:4]
        )
        cov = cut(coverage_cell(p), 300)
        sites = ", ".join(ref("S", x) for x in p["sites"]) or "no call site recorded"
        ev = [f"trace: {g['stage']} bs{g['bs']} x{g['launches']}; call sites {sites}"] if g else []
        ev += [f"fk_calls: {len(p['calls_doc'].split(', '))} calls"] if p.get("calls_doc") else []
        ev += [f"schemas: {len(p['schema_files'])}"] if p.get("schema_files") else []
        ev += [cut(p["why"], 200)] if p["why"] and p["status"] in ("needs_evidence", "ambiguous") else []
        out.append(
            f"| {i} | {LABEL[p['status']]} | {names} | {shape} | {share} | {calls} | {cov} | {'<br>'.join(ev)} |"
        )
    gone = [p for p in plist if p["status"] == "no_data"]
    if gone:
        out += [
            "",
            f"No data ({len(gone)} kernels, {sum(p['share'] + p['share_shared'] for p in gone):.2%} of all, "
            "not launched in the shape pass): "
            + "; ".join(f"{ref('K', p['kernels'][0]['kernel'])} {p['kernels'][0]['op_class']}" for p in gone),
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
    doc = {"notes": notes, "problems": plist, "refs": references(plist)}
    (out / "problems.json").write_text(json.dumps(doc, indent=1))
    (out / "problems.md").write_text(render(notes, plist))
    counts = defaultdict(int)
    for p in plist:
        counts[p["status"]] += 1
    print(
        f"{out / 'problems.md'}: {sum(len(v) for v in hot.values())} hot kernels, {len(schemas)} schemas -> "
        f"{len(plist)} entries {dict(counts)}"
    )
    return 0

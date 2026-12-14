"""A new op's axes, tensors and points from the framework function's served calls.

The calls are what a capture of the function's arguments records, or what a model's adapter computes from the
model's config (fuse_kernel/adapters/), one JSON document (format `fk-calls/1`):

    {"format": "fk-calls/1",
     "function": "<the dotted function the arguments are of>",          # optional, checked when given
     "calls": [{"rows": 96,                                             # the rows a call sees
                "label": "wq_b",                                        # optional: what the call is
                "per_step": 40,                                         # optional: calls a step (its layers)
                "args": {"x": {"shape": [96, 1280], "dtype": "bfloat16"},
                         "weight_scale": {"shape": [512, 40], "dtype": "float8_e8m0", "stored_as": "uint8"},
                         "out_dtype": "bfloat16"},                      # a scalar: its value
                "result": [{"shape": [96, 16384], "dtype": "bfloat16"}]}]}   # what it returns, in order

From several calls (several shapes, several row counts) the dims fall into axes: the dims equal to the call's rows
are the row axis; dims equal in every call are one axis where the code names them alike (`M, K = x.shape` and
`K = w.shape[1]`) or where their values change from call to call together, else an axis each (`apart` lists those
whose values are equal: the author's to merge where they are one); a block scale's dim (a tensor named for a scale, or an
E8M0 one) that is `ceil_div` of another by a power of two in every call is a derived axis, and the other gets that
power as its `multiple_of`. Names come from
the framework's own code where it unpacks a shape (`M, K = x.shape`, `N = weight.shape[0]`), else from the tensor.
A dim that is the rows plus a few (a prefix sum's rows + 1 entries) is a var axis of its own, tied to the row axis
by a constraint (`equals`: a derived axis reads constant axes only); one that is a multiple of them (k entries a
row, flattened) is two dims of the op's tensor, the rows and k (an axis of its own), which the framework's code
takes flat (`flat`: the dim the two are merged at). A tensor none of whose dims follows the rows is a weight. An E8M0 scale is drawn log-uniform in [2^-8, 1]. `per_step`
lets scaffold check the calls against the trace: at each row count their sum is the launches a step the trace
runs, else a linear is missing (from_trace.coverage).

An integer input addresses other tensors (`indices`): prefix sums, ids into a pool (which -1 may pad), a value a
row. What it holds is the op's to state, as one of the distributions AKLR has (`distributions`, `choices`); a
capture gives each integer tensor's `min` and `max`, which say whether -1 pads it.
"""

from __future__ import annotations

import ast
import json
import re
from collections import defaultdict
from pathlib import Path

ROW_HI = 65536  # the row axis's top, as the plugin contracts state it
_SCALE_NAME = re.compile(r"scale|^[A-Za-z]s$|_s$", re.I)
DTYPE_BOUNDS = {"bfloat16": "GEMM_BF16_SNR", "float16": "GEMM_FP16_SNR"}  # a dot's output; others: tolerance


class ShapeError(ValueError):
    pass


def load(path: Path) -> dict:
    document = json.loads(Path(path).read_text())
    if document.get("format", "fk-calls/1") != "fk-calls/1" or not document.get("calls"):
        raise ShapeError(f"{path}: not an fk-calls/1 document with calls")
    return document


def dim_names(
    functions: list[ast.FunctionDef], rename: dict[str, str] | None = None
) -> dict[tuple[str, int], str]:
    """(tensor, dim) -> the name the code gives that dim: `M, K = x.shape`, `N = w.shape[0]`, `n = w.size(0)`.
    `rename` maps a function's parameter to the caller's tensor it receives; the first function's names win."""
    names: dict[tuple[str, int], str] = {}
    for function in functions:
        for node in ast.walk(function):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target, value = node.targets[0], node.value
            tensor, dims = None, []
            if (
                isinstance(value, ast.Attribute)
                and value.attr == "shape"
                and isinstance(value.value, ast.Name)
            ):
                if isinstance(target, ast.Tuple) and all(isinstance(e, ast.Name) for e in target.elts):
                    tensor, dims = value.value.id, [(i, e.id) for i, e in enumerate(target.elts)]
            elif isinstance(target, ast.Name):
                if (
                    isinstance(value, ast.Subscript)
                    and isinstance(value.value, ast.Attribute)
                    and value.value.attr == "shape"
                    and isinstance(value.value.value, ast.Name)
                    and isinstance(value.slice, ast.Constant)
                ):
                    tensor, dims = value.value.value.id, [(value.slice.value, target.id)]
                elif (
                    isinstance(value, ast.Call)
                    and isinstance(value.func, ast.Attribute)
                    and value.func.attr == "size"
                    and isinstance(value.func.value, ast.Name)
                    and value.args
                    and isinstance(value.args[0], ast.Constant)
                ):
                    tensor, dims = value.func.value.id, [(value.args[0].value, target.id)]
            if tensor is None:
                continue
            tensor = (rename or {}).get(tensor, tensor) if function is not functions[0] else tensor
            for i, name in dims:
                if isinstance(i, int) and i >= 0:
                    names.setdefault((tensor, i), name)
    return names


def infer(
    calls: list[dict],
    inputs: list[str],
    outputs: list[str],
    names: dict[tuple[str, int], str],
    row_axis: str = "n_tokens",
    dotted_kernel: bool = False,
) -> dict:
    """The spec's axes, inputs, outputs and points from the calls: `inputs` are the caller's argument names the op
    takes, `outputs` the names of what it returns, in order."""
    tensors: dict[str, list[dict]] = {}
    for name in inputs:
        tensors[name] = []
        for call in calls:
            arg = call.get("args", {}).get(name)
            if not isinstance(arg, dict) or "shape" not in arg:
                raise ShapeError(f"a call has no tensor {name!r}: the calls name the caller's arguments")
            tensors[name].append(arg)
    for i, name in enumerate(outputs):
        tensors[name] = []
        for call in calls:
            result = call.get("result") or []
            if i >= len(result):
                raise ShapeError(f"a call has no result {i} ({name}): give each call's `result`")
            tensors[name].append(result[i])
    rows = [int(call["rows"]) for call in calls]
    dims = {
        (t, i): tuple(a["shape"][i] for a in args)
        for t, args in tensors.items()
        for i in range(len(args[0]["shape"]))
    }
    for t, args in tensors.items():
        if len({len(a["shape"]) for a in args}) != 1:
            raise ShapeError(f"{t}: its rank differs between calls")
    # the row axis, then groups of equal dims
    axis_of: dict[tuple[str, int], str] = {}
    values: dict[str, tuple] = {}
    row_values = tuple(rows)
    for key, vector in dims.items():
        if vector == row_values:
            axis_of[key] = row_axis
    values[row_axis] = row_values
    # dims that follow the rows another way, seen at two row counts: rows + c (a prefix sum's rows + 1 entries),
    # rows * k (k entries a row, flattened: an index list's)
    follows: dict[tuple[str, int], tuple[str, int]] = {}
    if len(set(rows)) > 1:
        for key, vector in dims.items():
            if key in axis_of:
                continue
            steps = {v - r for v, r in zip(vector, rows)}
            ratios = {v // r if v % r == 0 else 0 for v, r in zip(vector, rows)}
            parts = {r // v if v and r % v == 0 else 0 for v, r in zip(vector, rows)}
            if len(steps) == 1 and 0 < min(steps) <= 8:
                follows[key] = ("+", min(steps))
            elif len(ratios) == 1 and min(ratios) > 1:
                follows[key] = ("*", min(ratios))
            elif len(parts) == 1 and min(parts) > 1:  # a request's rows (8 verify rows a request): rows / k
                follows[key] = ("/", min(parts))
    by_value: dict[tuple, list] = defaultdict(list)
    for key, vector in dims.items():
        if key not in axis_of and key not in follows:
            by_value[vector].append(key)
    # one axis a group: (its values, a tag) -> its dims. Equal values alone do not make two dims one axis (a page's
    # tokens and the heads, both 32): the source naming them alike does, and so do values that change from call to
    # call together (an unnamed dim joins the one name that moves with it); every other dim is an axis of its own
    groups: dict[tuple, list] = {}
    for vector, keys in by_value.items():
        named: dict[str, list] = defaultdict(list)
        for key in keys:
            if key in names:
                named[names[key].lower()].append(key)
        unnamed = [k for k in keys if k not in names]
        for tag, members in named.items():
            groups[(vector, tag)] = members
        if len(set(vector)) > 1 and unnamed and len(named) <= 1:
            groups.setdefault((vector, next(iter(named), "")), []).extend(unnamed)
        else:
            for key in unnamed:
                groups[(vector, f"{key[0]}:{key[1]}")] = [key]
    derived: dict[tuple, tuple] = {}
    independent = []
    seen_first = {g: i for i, g in enumerate(groups)}

    def scale_like(key: tuple) -> bool:
        """A block scale's dim (`w_scale`, `As`, `x_s`, an E8M0's): what a derived axis is for."""
        first = tensors[key[0]][0]
        return bool(_SCALE_NAME.search(key[0]) or "e8m0" in first.get("dtype", "") or "stored_as" in first)

    # largest first: a dim is derived from one already independent (never from a derived one: no chains), a
    # block scale's only, an exact division before a rounded one
    for group in sorted(groups, key=lambda g: -max(g[0])):
        vector = group[0]
        found = []
        if all(scale_like(k) for k in groups[group]):
            for other in independent:
                for p in range(1, 9):
                    d = 1 << p
                    if all(-(-o // d) == v for o, v in zip(other[0], vector)) and any(
                        o != v for o, v in zip(other[0], vector)
                    ):
                        found.append((all(o % d == 0 for o in other[0]), -seen_first[other], other, d))
                        break
        base = max(found, key=lambda f: f[:2])[2:] if found else None
        if base:
            derived[group] = base
        else:
            independent.append(group)
    used = {row_axis}
    axis_name: dict[tuple, str] = {}
    # what the op produces first (a GEMM's n before its k), then the inputs, each in dim order
    order = [k for t in [*outputs, *inputs] for k in dims if k[0] == t]
    independent.sort(key=lambda g: min(order.index(k) for k in groups[g]))
    for group in independent:
        keys = groups[group]
        name = next((names[k].lower() for k in keys if k in names), None) or f"{keys[0][0]}_{keys[0][1]}"
        while name in used:
            name += "_"
        used.add(name)
        axis_name[group] = name
        for key in keys:
            axis_of[key] = name
        values[name] = group[0]
    # the axes kept apart though their values are equal in every call: the author's to merge where they are one
    apart = [
        sorted(axis_name[g] for g in independent if g[0] == vector)
        for vector in by_value
        if sum(1 for g in independent if g[0] == vector) > 1
    ]
    multiple: dict[str, int] = {}
    formula: dict[str, str] = {}
    for group, (base, d) in derived.items():
        keys = groups[group]
        tensor, i = keys[0]
        rank = len(tensors[tensor][0]["shape"])
        name = f"{tensor}_{('rows', 'columns')[i]}" if rank == 2 else f"{tensor}_d{i}"
        while name in used:
            name += "_"
        used.add(name)
        base_name = axis_name.get(base)
        if base_name is None:
            raise ShapeError(f"{tensor} dim {i} is derived from a dim that is derived itself")
        formula[name] = f"ceil_div({base_name}, {d})"
        multiple[base_name] = max(multiple.get(base_name, 1), d)
        for key in keys:
            axis_of[key] = name
        values[name] = group[0]
    per_row: dict[str, tuple[str, int]] = {}  # an axis of entries a row -> (its tensor, its value)
    equals: dict[str, str] = {}  # a var axis that follows the rows -> what it equals
    split: dict[
        tuple[str, int], str
    ] = {}  # a dim of rows * k entries -> k's axis: two dims of the op's tensor
    over: dict[
        int, str
    ] = {}  # rows / k -> its one axis: every dim of that many (a table's rows, their lengths)
    for key, (op, n) in follows.items():
        tensor, i = key
        if op == "/":
            if n not in over:
                name = f"{tensor}_d{i}"
                while name in used:
                    name += "_"
                used.add(name)
                over[n] = name
                equals[name] = f"ceil_div({row_axis}, {n})"
                values[name] = dims[key]
            axis_of[key] = over[n]
        elif op == "+":
            name = f"{tensor}_entries" if len(tensors[tensor][0]["shape"]) == 1 else f"{tensor}_d{i}"
            while name in used:
                name += "_"
            used.add(name)
            equals[name] = f"{row_axis} + {n}"
            axis_of[key] = name
            values[name] = dims[key]
        else:
            per = f"{tensor}_per_row"
            while per in used:
                per += "_"
            used.add(per)
            per_row[per] = (tensor, n)
            values[per] = tuple(n for _ in rows)
            split[key] = per
    axes: dict[str, dict] = {row_axis: {"doc": "Rows of the call.", "lo": 1, "hi": ROW_HI, "var": True}}
    for group in independent:
        name = axis_name[group]
        tensor, i = groups[group][0]
        step = multiple.get(name, 1)
        axes[name] = {
            "doc": f"{tensor}'s dim {i}.",
            "lo": step,
            "hi": max(ROW_HI, max(group[0])),
            **({"multiple_of": step} if step > 1 else {}),
        }
    for name, (tensor, n) in per_row.items():
        axes[name] = {"doc": f"{tensor}'s entries a row.", "lo": 1, "hi": max(ROW_HI, n)}
    for name, f in formula.items():
        tensor = name.rsplit("_", 1)[0]
        axes[name] = {"doc": f"{tensor}'s {name.rsplit('_', 1)[1]}: {f}.", "derived": f}
    for name, f in equals.items():
        tensor = name.rsplit("_", 1)[0]
        if f.startswith("ceil_div("):
            axes[name] = {
                "doc": f"{tensor}'s {name.rsplit('_', 1)[1]}: {f}.",
                "lo": 1,
                "hi": ROW_HI,
                "var": True,
                "equals": f,
            }
            continue
        n = int(f.rsplit("+", 1)[1])
        axes[name] = {
            "doc": f"{tensor}'s {name.rsplit('_', 1)[1]}: {f}.",
            "lo": 1 + n,
            "hi": ROW_HI + n,
            "var": True,
            "equals": f,
        }
    if any(v != row_values for k, v in dims.items() if axis_of.get(k) == row_axis):
        raise ShapeError("a dim follows the rows in some calls only")
    rowish = {row_axis, *equals}  # what follows the rows
    spec_inputs, spec_outputs = {}, {}
    for t, args in tensors.items():
        dtype = {a["dtype"] for a in args}
        if len(dtype) != 1:
            raise ShapeError(
                f"{t}: dtypes {sorted(dtype)} across calls (one contract a dtype: split the calls)"
            )
        shape: list[str] = []
        for i in range(len(args[0]["shape"])):
            shape += [row_axis, split[(t, i)]] if (t, i) in split else [axis_of[(t, i)]]
        entry = {"doc": f"{t}.", "shape": shape, "dtype": dtype.pop()}
        if not shape:  # a 0-dim tensor (a global scale): one value, which the route views as [1]
            entry["shape"], entry["held_0d"] = [1], True
        flat = [i for i in range(len(args[0]["shape"])) if (t, i) in split]
        if flat:
            entry["flat"] = flat[0]  # the framework's tensor holds the rows and their k entries as one dim
        stored = {a.get("stored_as") for a in args} - {None}
        if stored:
            entry["stored_as"] = stored.pop()
        if t in outputs:
            if dotted_kernel and entry["dtype"] in DTYPE_BOUNDS:
                entry["bound"] = DTYPE_BOUNDS[entry["dtype"]]
            spec_outputs[t] = entry
            continue
        if not set(entry["shape"]) & rowish:
            entry["lifetime"] = "weight"
        if entry["dtype"] == "float8_e8m0":
            entry["log_uniform"] = [-8, 0]
        spec_inputs[t] = entry
    mx = mx_pairs(spec_inputs, spec_outputs, axes, values)
    apart = [g for g in ([a for a in group if "derived" not in axes[a]] for group in apart) if len(g) > 1]
    constant = [n for n in axes if not axes[n].get("var") and "derived" not in axes[n]]
    points: dict[tuple, dict] = {}
    for c, call in enumerate(calls):
        key = tuple(values[n][c] for n in constant)
        point = points.setdefault(key, {"axes": dict(zip(constant, key)), "labels": []})
        if call.get("label") and call["label"] not in point["labels"]:
            point["labels"].append(call["label"])
    scalars = {}
    for call in calls:
        for name, value in call.get("args", {}).items():
            if not isinstance(value, dict):
                scalars.setdefault(name, set()).add(json.dumps(value))
    return {
        "axes": axes,
        "inputs": spec_inputs,
        "outputs": spec_outputs,
        "points": list(points.values()),
        "rows": sorted(set(rows)),
        "row_axis": row_axis,
        "scalars": {n: json.loads(v.pop()) for n, v in scalars.items() if len(v) == 1},
        "apart": apart,
        "mx": mx,
    }


_MX_GROUPS = (16, 32)  # values a scale in the MX formats


def allocations(
    calls: list[dict], found: dict, inputs: list[str], outputs: list[str], skip: set[str] = frozenset()
) -> dict[str, list[str] | None]:
    """Each output's dims as expressions of the inputs' shapes (`q.shape[0]`), for a baseline the caller hands its
    outputs to, called with none: a dim on an axis an input has, that input's; an MX pair's scales, the values' with
    the last over the group; else the first expression of one input's dims that is the dim in every call (a dim, a
    product of two, either over a power of two), which the report says, as values alone found it. None where no
    expression is the dim in every call. `skip`: inputs whose shape is not the framework's (a flat-held one)."""
    held = [n for n in inputs if n not in skip and all(isinstance(c["args"].get(n), dict) for c in calls)]
    by_axis: dict[str, str] = {}
    for name in held:
        for i, axis in enumerate(found["inputs"][name]["shape"]):
            by_axis.setdefault(axis, f"{name}.shape[{i}]")
    shapes = {name: [c["args"][name]["shape"] for c in calls] for name in held}
    candidates: list[tuple[str, list[int]]] = []
    for name, seen in shapes.items():
        rank = len(seen[0])
        candidates += [(f"{name}.shape[{i}]", [s[i] for s in seen]) for i in range(rank)]
    for name, seen in shapes.items():
        rank = len(seen[0])
        candidates += [
            (f"{name}.shape[{i}] * {name}.shape[{j}]", [s[i] * s[j] for s in seen])
            for i in range(rank)
            for j in range(i + 1, rank)
        ]
    candidates += [
        (f"({e}) // {1 << p}", [v // (1 << p) for v in vs]) for e, vs in list(candidates) for p in range(1, 7)
    ]
    out: dict[str, list[str] | None] = {}
    scales = {m["scales"]: m for m in found.get("mx", [])}
    for j, name in enumerate(outputs):
        dims = []
        for d, axis in enumerate(found["outputs"][name]["shape"]):
            if axis in by_axis:
                dims.append(by_axis[axis])
                continue
            want = [c["result"][j]["shape"][d] for c in calls]
            dims.append(next((e for e, vs in candidates if vs == want), None))
        out[name] = None if None in dims else dims
    for name, pair in scales.items():
        values = out.get(pair["values"])
        if values:
            out[name] = [*values[:-1], f"({values[-1]}) // {pair['group']}"]
    return out


def mx_pairs(inputs: dict, outputs: dict, axes: dict, values: dict) -> list[dict]:
    """The outputs that are an MX block format's pair: fp8 values and a byte scale a group of them (the scales' last
    dim the values' over 16 or 32 in every call, the dims before it the same). Neither is right or wrong alone (a
    scale a step off with its values a step the other way is the same number): each pair is marked for the
    reference's check to decode together (`bound`), and the scales' last axis is derived from the values' where no
    other tensor has it. [{"values", "scales", "group"}]"""
    found = []
    for v, vs in outputs.items():
        if not vs["dtype"].startswith(("float8_e4m3", "float8_e5m2")):
            continue
        for n, ss in outputs.items():
            if ss["dtype"] not in ("uint8", "float8_e8m0") or len(ss["shape"]) != len(vs["shape"]):
                continue
            if ss["shape"][:-1] != vs["shape"][:-1] or ss.get("bound") == "mx_scales":
                continue
            last, scale = vs["shape"][-1], ss["shape"][-1]
            if last not in values or scale not in values:
                continue
            ratios = {a // b if b and a % b == 0 else 0 for a, b in zip(values[last], values[scale])}
            group = ratios.pop() if len(ratios) == 1 else 0
            if group not in _MX_GROUPS:
                continue
            found.append({"values": v, "scales": n, "group": group})
            vs["bound"], ss["bound"] = "mx", "mx_scales"
            elsewhere = [t for t, s in {**inputs, **outputs}.items() if t != n and scale in s["shape"]]
            # a scale's axis derived from another by a power of two in every call (head_dim / 2 where the values
            # are heads x head_dim over 32) is a coincidence where the pair says otherwise: the pair's relation
            coincident = "derived" in axes[scale] and not axes[scale]["derived"].startswith(
                (f"{last} ", f"ceil_div({last},")
            )
            if not elsewhere and ("derived" not in axes[scale] or coincident) and not axes[scale].get("var"):
                axes[scale] = {
                    "doc": f"{n}'s scales a row, one a {group} values.",
                    "derived": f"{last} // {group}",
                }
            break
    return found


# -- index inputs
_INTEGERS = ("int16", "int32", "int64", "uint16", "uint32", "uint64")
# what an index input is -> the words of a distribution's doc that say it draws one like it
_ROLES = {
    "offsets": ("cumulative", "partition", "offsets"),
    "slots": ("slot", "top-k", "paged table", "-1 for none"),
    "per_row": ("visible length of a context", "integers in [lo, hi]", "field of a packed"),
}


def _common(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _partner(name: str, candidates: list[str]) -> str | None:
    """The candidate sharing the longest leading part of `name` (at least 2 characters), if one does."""
    scored = sorted(((_common(name, c), c) for c in candidates if c != name), reverse=True)
    if len(scored) == 1:
        return scored[0][1]
    if not scored or scored[0][0] < 2 or scored[1][0] == scored[0][0]:
        return None
    return scored[0][1]


def describe(info: dict, shape: list[str], axes: dict) -> str:
    """An index or byte input's `what` with its shape as the spec has it now (an axis renamed, its name)."""
    sizes = " x ".join(str(axes.get(a, {}).get("equals", axes.get(a, {}).get("derived", a))) for a in shape)
    return info["what"].replace("{sizes}", sizes)


def indices(found: dict, calls: list[dict], row_axis: str) -> dict[str, dict]:
    """Each integer input of `found` (infer's result: the tensors that address others): {name: {"kind" (offsets:
    prefix sums of rows + 1 entries; per_row: one value a row, a position or a length; slots: ids into a pool),
    "what" it looks like it is, "of" (the tensor it addresses, by the name they share), "values" (the least and the
    most the calls give, a capture's `min` and `max`; None without), "pads" (-1 in it: None without values)}}."""
    axes, inputs = found["axes"], found["inputs"]
    ints = [n for n, s in inputs.items() if s["dtype"] in _INTEGERS]
    pools = [n for n, s in inputs.items() if n not in ints and s.get("lifetime") == "weight"]
    out = {}
    for name in ints:
        shape = inputs[name]["shape"]
        # "{sizes}": the input's shape, written where the text is shown (`describe`), so a renamed axis follows
        if len(shape) == 1 and axes[shape[0]].get("equals", "").startswith(f"{row_axis} + "):
            kind, of = "offsets", _partner(name, [n for n in ints if n != name])
            what = (
                f"prefix sums ({{sizes}} entries): where each row's entries of {of or 'an index list'} start"
            )
        elif shape == [row_axis]:
            kind, of = "per_row", _partner(name, [n for n in inputs if n not in ints])
            what = f"a value a row (a position or a length{f', of {of} rows' if of else ''})"
        args = [c.get("args", {}).get(name) or {} for c in calls]
        lows, highs = [a.get("min") for a in args], [a.get("max") for a in args]
        values = None if None in lows or None in highs else {"min": min(lows), "max": max(highs)}
        if not (
            len(shape) == 1 and axes[shape[0]].get("equals", "").startswith(f"{row_axis} + ")
        ) and shape != [row_axis]:
            kind, of = "slots", _partner(name, pools)
            what = f"ids of {of}'s rows ({{sizes}} entries)" if of else "indices ({sizes} entries)"
        out[name] = {
            "kind": kind,
            "what": what,
            "of": of,
            "values": values,
            "pads": None if values is None else values["min"] < 0,
        }
    # a table of pages no name ties to its pool (a block table's ids into a KV cache): the table of the most rows
    # (two dims or more, its ids the largest) gets the pool its ids fit
    tables = [
        n for n, i in out.items() if i["kind"] == "slots" and not i["of"] and len(inputs[n]["shape"]) > 1
    ]
    tables = [n for n in tables if out[n]["values"]]
    if tables:
        table = max(tables, key=lambda n: out[n]["values"]["max"])
        pool = _pool_by_range(out[table]["values"], pools, found)
        if pool:
            out[table]["of"] = pool
            out[table]["what"] = f"ids of {pool}'s rows ({{sizes}} entries)"
    return out


def _pool_by_range(values: dict | None, pools: list[str], found: dict) -> str | None:
    """The pool a slot index addresses where no name says it (a block table's pages of a KV cache): the largest of
    the weights whose rows outnumber every id the calls hold, if one is the largest."""
    if not values or not found["points"]:
        return None
    first = found["points"][0]["axes"]

    def rows(n):
        return first.get(found["inputs"][n]["shape"][0], 0) if found["inputs"][n]["shape"] else 0

    def size(n):
        total = 1
        for a in found["inputs"][n]["shape"]:
            total *= first.get(a, 1) if isinstance(a, str) else a
        return total

    fit = sorted((size(n), n) for n in pools if rows(n) > values["max"])
    if not fit or (len(fit) > 1 and fit[-1][0] == fit[-2][0]):
        return None
    return fit[-1][1]


POOL_FLOOR = 4096  # the least rows a drawn pool gets
POOL_HI = 1 << 24  # a pool axis's bound: any server's pool


def pools(found: dict, index: dict, row_axis: str) -> dict[str, dict]:
    """The pools the index inputs address (a KV cache's pages, a table's positions: dim 0 of their `of`): var axes
    of any size (the kernel does not depend on them: a schema serving one pool serves a server's of any size), out
    of the points, drawn small in the workloads (`draw`): the served size copied would draw gigabytes a trial. A pool
    gets room for each row's entries apart at the most rows served, at least POOL_FLOOR rows, a power of two, never
    more than served; its axis's doc says both. {axis: {"tensor", "index", "served", "drawn"}}; the points and the
    axes are changed in place."""
    axes, inputs = found["axes"], found["inputs"]
    most = max(found["rows"])
    out: dict[str, dict] = {}
    for name, info in index.items():
        pool = info.get("of")
        if info["kind"] == "offsets" or pool not in inputs:
            continue
        shape = inputs[pool]["shape"]
        axis = shape[0]
        if axis == row_axis or axes[axis].get("var") or "derived" in axes[axis] or axis in out:
            continue
        served, drawn = set(), set()
        for point in found["points"]:
            values = point["axes"]
            entries = 1
            for a in inputs[name]["shape"]:
                if a != row_axis and not axes[a].get("var"):
                    entries *= values.get(a, 1)
            slots = 1  # a pool row's slots: its dims between the first and the last (a page's tokens)
            for a in shape[1:-1] if len(shape) > 2 else ():
                slots *= values.get(a, 1)
            need = max(POOL_FLOOR, -(-most * entries // slots))
            small = min(values[axis], 1 << (need - 1).bit_length())
            served.add(values.pop(axis))
            drawn.add(small)
        out[axis] = {"tensor": pool, "index": name, "served": max(served), "drawn": max(drawn)}
        # a var axis of any size (a KV cache's rows): the kernel does not depend on it, so a schema serving one pool
        # serves them all, the server's own of whatever size; its workloads draw `draw` rows
        axes[axis] = {
            "doc": f"Rows of {pool}, the pool {name} addresses: {max(served)} served, drawn {max(drawn)} (the "
            "author's to set); any size.",
            "lo": 1,
            "hi": max(POOL_HI, max(served)),
            "var": True,
            "any_size": True,
            "draw": max(drawn),
        }
    if out:  # points the served pools alone told apart are one now
        merged: dict[tuple, dict] = {}
        for point in found["points"]:
            key = tuple(sorted(point["axes"].items()))
            kept = merged.setdefault(key, {"axes": point["axes"], "labels": []})
            kept["labels"] += [label for label in point["labels"] if label not in kept["labels"]]
        found["points"] = list(merged.values())
    return out


# -- byte inputs: a format's codes and scales in uint8
_BYTES = ("uint8",)


def packed(found: dict) -> dict[str, dict]:
    """The inputs of raw bytes (uint8, not a block scale): a format's codes and scales (an fp8 KV cache's pages),
    which a draw of any bytes breaks (NaN codes, huge scales): their distribution is the author's to pick, as an
    index input's is ({"kind": "bytes", "what", ...})."""
    out = {}
    for name, s in found["inputs"].items():
        if s["dtype"] not in _BYTES or "stored_as" in s or _SCALE_NAME.search(name):
            continue
        out[name] = {
            "kind": "bytes",
            "what": "packed bytes ({sizes}): a format's codes and scales, which any bytes drawn break (NaN codes, "
            "huge scales)",
            "of": None,
            "values": None,
            "pads": None,
        }
    return out


def _constants(tree: ast.Module) -> dict:
    """A module's names bound to constants (`A, B = 576, 8` too)."""
    found: dict = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target, value = node.targets[0], node.value
        pairs = (
            zip(target.elts, value.elts)
            if isinstance(target, ast.Tuple) and isinstance(value, ast.Tuple)
            else [(target, value)]
        )
        for t, v in pairs:
            if isinstance(t, ast.Name):
                try:
                    found[t.id] = eval(
                        compile(ast.Expression(v), "<constant>", "eval"), {"__builtins__": {}}, found
                    )
                except Exception:  # noqa: BLE001 (not a constant: left out)
                    pass
    return found


def _shape_needs(tree: ast.Module, cls: ast.ClassDef) -> dict:
    """What a distribution's `sample` requires of the shape, read from it and the module functions it hands the
    shape to: {"trailing": the last dims, "rank"}; {} where it says nothing source can read."""
    constants = _constants(tree)
    functions = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    sample = next((f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "sample"), None)
    if sample is None:
        return {}
    bodies = [sample] + [
        functions[c.func.id]
        for c in ast.walk(sample)
        if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in functions
    ]

    def value(node):
        return eval(compile(ast.Expression(node), "<need>", "eval"), {"__builtins__": {}}, constants)

    needs: dict = {}
    for body in bodies:
        for node in ast.walk(body):
            if not (isinstance(node, ast.Compare) and isinstance(node.ops[0], ast.NotEq)):
                continue
            left, right = ast.unparse(node.left), node.comparators[0]
            try:
                if left.startswith("tuple(shape[-") and isinstance(right, ast.Tuple):
                    needs["trailing"] = tuple(value(e) for e in right.elts)
                elif left == "shape[-1]":
                    needs["trailing"] = (value(right),)
                elif left == "len(shape)":
                    needs["rank"] = value(right)
                elif re.fullmatch(r"shape\[\d+\]", left):
                    needs.setdefault("at", {})[int(left[6:-1])] = value(right)
            except Exception:  # noqa: BLE001 (a test source cannot evaluate: left out)
                continue
    if "at" in needs and "rank" in needs:  # shape[i] of a fixed rank: the trailing dims from i
        at = needs.pop("at")
        needs["trailing"] = tuple(at.get(i, None) for i in range(min(at), needs["rank"]))
    needs.pop("at", None)
    return needs


def byte_distributions(aklr: Path | None) -> list[dict]:
    """The distributions AKLR's semantics define that draw uint8 (their `accepts_dtype` names it), each with what its
    draw requires of the shape (`needs`), read from the checkout's source."""
    folder = _semantics(aklr)
    found = []
    for path in sorted(folder.glob("*.py")) if folder else []:
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            accepts = next(
                (f for f in node.body if isinstance(f, ast.FunctionDef) and f.name == "accepts_dtype"), None
            )
            if accepts is None or "UINT8" not in ast.unparse(accepts):
                continue
            doc = (ast.get_docstring(node) or "").replace("\n", " ")
            found.append({"name": node.name, "doc": doc, "needs": _shape_needs(tree, node)})
    return found


def byte_choices(dims: list[int], available: list[dict]) -> list[dict]:
    """The byte distributions for a tensor of `dims`: {"use", "doc", "fits" (its shape is what the draw takes, or is
    with a dim of 1 added: `note` says where), "note"}; those that fit first."""
    out = []
    for d in available:
        needs = d["needs"]
        trailing, rank = needs.get("trailing"), needs.get("rank")
        fits, note = False, ""
        if trailing:
            n = len(trailing)
            exact = list(dims[-n:]) == list(trailing) and (rank is None or rank == len(dims))
            wanted = [t for t in trailing if t != 1]
            ones = 1 in trailing and list(dims[-len(wanted) :]) == wanted
            fits = exact or ones
            if ones and not exact:
                shown = ", ".join(str(t) for t in trailing)
                note = f"takes [..., {shown}]: the op's tensor with a dim of 1 there (view it so where the framework's runs)"
        first = re.split(r"(?<=[.;])\s", d["doc"], maxsplit=1)[0].rstrip(".;")
        out.append({"use": f"{d['name']}()", "doc": first, "fits": fits, "note": note})
    return sorted(out, key=lambda c: not c["fits"])


def _semantics(aklr: Path | None) -> Path | None:
    for root in [aklr, Path(__file__).resolve().parents[3]]:  # the given checkout, else the one beside this
        if root is not None and (Path(root) / "aklr" / "core" / "contract" / "semantics").is_dir():
            return Path(root) / "aklr" / "core" / "contract" / "semantics"
    return None


def distributions(aklr: Path | None) -> list[dict]:
    """The distributions AKLR's semantics define that draw integers, read from the checkout's source (nothing is
    imported; no checkout: none): {"name", "kind", "fields" (those with no default), "doc"}."""
    found = []
    for root in [aklr, Path(__file__).resolve().parents[3]]:  # the given checkout, else the one beside this
        if root is None:
            continue
        folder = Path(root) / "aklr" / "core" / "contract" / "semantics"
        if folder.is_dir():
            break
    else:
        return []
    for path in sorted(folder.glob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.ClassDef):
                continue
            kind, fields = None, []
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    text = ast.unparse(item.annotation)
                    if item.target.id == "kind" and "Literal" in text:
                        kind = ast.literal_eval(item.value) if item.value is not None else None
                    elif "ClassVar" not in text and item.value is None:
                        fields.append(item.target.id)
            accepts = next(
                (f for f in node.body if isinstance(f, ast.FunctionDef) and f.name == "accepts_dtype"), None
            )
            if kind is None or accepts is None:
                continue
            doc = (ast.get_docstring(node) or "").replace("\n", " ")
            found.append({"name": node.name, "kind": kind, "fields": fields, "doc": doc, "accepts": accepts})
    integral = {d["name"] for d in found if _takes_integers(d["accepts"], set())}
    integral |= {d["name"] for d in found if _takes_integers(d["accepts"], integral)}
    return [{k: v for k, v in d.items() if k != "accepts"} for d in found if d["name"] in integral]


def _takes_integers(accepts: ast.FunctionDef, integral: set[str]) -> bool:
    """Whether `accepts_dtype` takes int32 (read from its source: a guard that turns away what is not integral,
    a return of an integer dtype test, or of an integer distribution's own `accepts_dtype`)."""
    for node in ast.walk(accepts):
        if isinstance(node, ast.If) and "is_integral" in ast.unparse(node.test):
            body = node.body[0] if len(node.body) == 1 else None
            if (
                isinstance(body, ast.Return)
                and isinstance(body.value, ast.Constant)
                and body.value.value is False
            ):
                return ast.unparse(node.test).startswith("not ")
        if isinstance(node, ast.Return) and node.value is not None:
            text = ast.unparse(node.value)
            if "INT32" in text or "INT64" in text:
                return True
            if "is_integral" in text:
                return not text.startswith("not ")
            value = node.value
            if (
                isinstance(value, ast.Call)
                and isinstance(value.func, ast.Attribute)
                and value.func.attr == "accepts_dtype"
                and isinstance(value.func.value, ast.Call)
                and isinstance(value.func.value.func, ast.Name)
            ):
                return value.func.value.func.id in integral
    return False


def choices(role: str, available: list[dict]) -> list[dict]:
    """The distributions for an index input of `role`: {"use" (the class and the fields to give), "doc" (its doc's
    first sentence), "fits" (its doc says it draws one like it: those first)}."""
    words = _ROLES.get(role, ())
    out = []
    for d in available:
        first = re.split(r"(?<=[.;])\s", d["doc"], maxsplit=1)[0].rstrip(".;")
        fields = ", ".join(f"{f}=..." for f in d["fields"])
        out.append(
            {"use": f"{d['name']}({fields})", "doc": first, "fits": any(w in d["doc"].lower() for w in words)}
        )
    return sorted(out, key=lambda c: not c["fits"])

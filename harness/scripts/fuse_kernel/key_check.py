# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Whether the calls serving makes reach an op's kernels through its dispatch key, on the CPU: the arguments a
route hands the op, as serving holds them (shapes, dtypes, strides, offsets, which allocation each sits in), put
to the dispatch table the op's schemas make, as a server builds it.

    python3 -m fuse_kernel key-check --schema FILE|DIR [--schema ...] --calls FILE|DIR [--calls ...]
        [--arg PARAM=NAME ...] [--set PARAM=JSON ...] [--graph PARAM=JSON ...] [--expect VERDICT[,VERDICT]]
        [--min-speedup X] [--key-source]

route-check holds a route's parameters to the framework's function; opcheck and validate draw the op's inputs from
its own contract. Neither sees an argument serving shapes otherwise, and the key then turns every call away
(out_of_contract) while validate passes: a query handed as the first 512 columns of a [T, H, 576] buffer (its
heads not dense), a scale held as a 0-dim tensor where the contract has (1,), a length a graph capture sets to the
model's whole context. This runs the key on such calls before a card is asked for.

The calls are fk-calls/1 documents (shapes.py): a capture's (`serve_trace.sh --calls`, capture/fk_calls.py: its
<function>.<pid>.calls.json, eager calls, a tensor's strides, storage offset and address with it) or one written
by hand from the framework's source. A directory is read for its *.json documents. A call's `args` hold each
parameter of the op by its name (`--arg PARAM=NAME` or the document's "rename": {PARAM: NAME} takes it from a
captured argument of another name, `NAME[i]` an item of a list; `--set PARAM=JSON` gives every call a value the
route adds, a layout fact, an attr), a scalar as its value, a tensor as

    {"shape": [...], "dtype": "bfloat16",          # a dim may be an expression of the call's rows: "rows", "8*rows"
     "stride": [...],                             # elements; left out: contiguous
     "storage_offset": 0,                         # elements from the allocation's start (a slice from row r: r * row)
     "storage": "kv", "at": 0,                    # tensors naming one storage share an allocation, each "at" its
                                                  # bytes from its start (left out: an allocation of its own)
     "align": 8,                                  # the allocation's address is a multiple of this and of no larger
                                                  # power of two (left out: of every one)
     "ptr": 140230...}                            # a captured address: taken as is, the above ignored

an output dtype as {"torch_dtype": "bfloat16"}, a tuple as {"tuple": [4095, 0]} (JSON has lists only, and a
contract's tuple-valued parameter compares to a tuple); a parameter left out takes the op's default (a required one
left out is an error). The document's own "args" go to every call that does not give that name. A call's
"label" names it (calls of one label, or with none of one row count, are one group: a capture's many calls a row
count), "expect" the verdict it should get, or a list of those it may (SERVED unless given, or `--expect`'s:
NO_WORKLOAD for a width no schema lists; SERVED,NO_WORKLOAD for a capture's eager calls at any rows), either by
mode as {"graph": ..., "eager": ...}. "graph" and "eager", in a call or the document, are changes to its args in
that mode (a tensor's fields merged into its own, null removing one): vLLM 0.35 captures its graphs with
max_seq_len at max_model_len, where an eager call has the batch's. Where either is given each call is checked in
both modes; `--graph PARAM=JSON` adds a graph change to every call (a capture's calls are eager).

Each group prints one line: its verdict (SERVED, NO_WORKLOAD, NOT_MEASURED, NOT_QUALIFIED, INACCURATE, NO_SCHEMA or
OUT_OF_CONTRACT), the one expected, and two changed calls the key must turn away: a tensor in a dtype the
contract does not allow, and a tensor's shape changed (one whose last dim is 1 made 0-dim, a scale's way, else a
dim added). Either one served says the key does not check that. An OUT_OF_CONTRACT call names the arguments the
key turns away: each argument put alone into a call the contract takes (a schema's workload at the call's own
sizes), each one that is turned away there said with what it is and what the contract takes; where no single
argument is, the overlaps between a tensor the kernel writes and the others, then the contract's constraints.
Exit 0 when every group gets its expected verdict and every changed call is turned away, 1 otherwise, 2 on a
document or schema that cannot be read.

Meta tensors stand in for serving's (a KV pool of gigabytes costs nothing), at made-up addresses: the key reads
pointers for their 16-byte alignment and for overlaps between a written tensor and the rest, and meta tensors all
sit at 0. No GPU: a call is taken as an eager one (warmed points only matter inside a capture).
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MODES = ("graph", "eager")
VERDICTS = (
    "SERVED",
    "NO_WORKLOAD",
    "NOT_MEASURED",
    "NOT_QUALIFIED",
    "INACCURATE",
    "NO_SCHEMA",
    "NOT_WARMED",
    "OUT_OF_CONTRACT",
)
REJECTED = "OUT_OF_CONTRACT"
_SPACING = 1 << 44  # one made-up allocation's span (16 TiB): no two of them overlap
_SERVED_BASE = 1 << 56  # the served call's allocations: above any device address a capture records
_STANDIN_BASE = 1 << 58  # the stand-in arguments' allocations
_ALIGN_CAP = 256  # alignments are said up to this
_OTHER_DTYPES = ("float32", "bfloat16", "float16", "int32", "int64", "uint8")
_STANDINS = 32  # workloads tried as stand-ins, a schema


class KeyCheckError(ValueError):
    """A document, a schema or an argument that cannot be read: exit 2."""


_FRESH_BASE = 1 << 59  # a result's allocations (an op's, a clone's): each a new storage of its own
_FRESH = itertools.count()


def _fresh() -> int:
    """A new storage's address: aligned past any the key reads (_SPACING apart)."""
    return _FRESH_BASE + next(_FRESH) * _SPACING


def _same_storage(a, b) -> bool:
    try:
        return a.untyped_storage()._cdata == b.untyped_storage()._cdata
    except (RuntimeError, AttributeError):
        return a is b


def _unwrap(value):
    if isinstance(value, Placed):
        return value._tensor
    if isinstance(value, (list, tuple)):
        return type(value)(_unwrap(v) for v in value)
    if isinstance(value, dict):
        return {k: _unwrap(v) for k, v in value.items()}
    return value


class Placed:
    """A meta tensor at a made-up device address: the key reads its shape, dtype, strides and layout from the
    tensor, and `data_ptr()` from `base`, the address of its storage's first element, plus its storage offset in
    bytes. What a route makes of it is placed as serving's would be: a view (a slice, view, as_strided, a transpose)
    keeps its storage's address, so a slice from row r reads base + r * row bytes (a mixed step's prefill rows after
    its decode rows, at an alignment the row count sets); an op's result or a clone is a new storage at a new aligned
    address, overlapping nothing. Methods, indexing, operators and torch functions all go through it."""

    def __init__(self, tensor, base: int) -> None:
        object.__setattr__(self, "_tensor", tensor)
        object.__setattr__(self, "_base", base)

    def data_ptr(self) -> int:
        return self._base + self._tensor.storage_offset() * self._tensor.element_size()

    def _wrap(self, out):
        """A tensor this one gave: at its storage's address where it is a view of it, else at a new one."""
        import torch

        if not torch.is_tensor(out):
            return out
        return Placed(out, self._base if _same_storage(out, self._tensor) else _fresh())

    def __getattr__(self, name: str):
        value = getattr(self._tensor, name)
        if callable(value):

            def method(*args, **kwargs):
                out = value(*_unwrap(args), **_unwrap(kwargs))
                return type(out)(self._wrap(o) for o in out) if isinstance(out, tuple) else self._wrap(out)

            return method
        return self._wrap(value)

    def __getitem__(self, index):
        return self._wrap(self._tensor[_unwrap(index)])

    def __len__(self) -> int:
        return len(self._tensor)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        """torch.<function> on placed tensors: a result that views one of them at its storage's address, any other
        at a new one."""
        import torch

        placed = [
            a for a in (*args, *(kwargs or {}).values()) for a in (a if isinstance(a, (list, tuple)) else [a])
        ]
        placed = [a for a in placed if isinstance(a, Placed)]
        out = func(*_unwrap(args), **_unwrap(kwargs or {}))

        def wrap(t):
            if not torch.is_tensor(t):
                return t
            source = next((p for p in placed if _same_storage(t, p._tensor)), None)
            return Placed(t, source._base if source is not None else _fresh())

        return type(out)(wrap(o) for o in out) if isinstance(out, (tuple, list)) else wrap(out)

    def __setattr__(self, name: str, value) -> None:
        """A layout fact set on the tensor (FactLocation.set_on_tensor) goes on the meta tensor."""
        setattr(self._tensor, name, value)

    def __repr__(self) -> str:
        return f"Placed({describe(self)})"


def _operator(name: str):
    def apply(self, *other):
        return Placed(getattr(self._tensor, name)(*_unwrap(other)), _fresh())

    apply.__name__ = name
    return apply


for _op in (
    "add",
    "sub",
    "mul",
    "truediv",
    "floordiv",
    "mod",
    "pow",
    "matmul",
    "and",
    "or",
    "xor",
    "lshift",
    "rshift",
):
    for _name in (f"__{_op}__", f"__r{_op}__"):
        setattr(Placed, _name, _operator(_name))
for _name in ("__neg__", "__invert__", "__abs__", "__lt__", "__le__", "__gt__", "__ge__"):
    setattr(Placed, _name, _operator(_name))


def _int(text, rows: int | None, what: str) -> int:
    """An int as written, or an expression of `rows` (the call's rows) in + - * // and parentheses."""
    if isinstance(text, bool) or not isinstance(text, (int, str)):
        raise KeyCheckError(f"{what}: {text!r} is not an int or an expression of rows")
    if isinstance(text, int):
        return text
    operators = {
        ast.Add: int.__add__,
        ast.Sub: int.__sub__,
        ast.Mult: int.__mul__,
        ast.FloorDiv: int.__floordiv__,
    }

    def value(node) -> int:
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.Name) and node.id == "rows":
            if rows is None:
                raise KeyCheckError(f"{what}: {text!r} reads rows, and the call gives none")
            return rows
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        raise KeyCheckError(f"{what}: {text!r} is not an expression of rows")

    try:
        return value(ast.parse(text, mode="eval").body)
    except SyntaxError:
        raise KeyCheckError(f"{what}: {text!r} is not an expression of rows") from None


def _dtype(name, what: str):
    import torch

    dtype = getattr(torch, str(name).removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype):
        raise KeyCheckError(f"{what}: {name!r} is not a torch dtype")
    return dtype


def is_tensor_doc(value) -> bool:
    return isinstance(value, dict) and "shape" in value and "dtype" in value


def _contiguous(shape: list[int]) -> list[int]:
    stride, step = [], 1
    for d in reversed(shape):
        stride.append(step)
        step *= max(d, 1)
    return stride[::-1]


def _meta(doc: dict, rows: int | None, name: str):
    """The tensor `doc` describes, on the meta device, over a storage just large enough."""
    import torch

    shape = [_int(d, rows, f"{name}.shape") for d in doc["shape"]]
    dtype = _dtype(doc["dtype"], f"{name}.dtype")
    stride = doc.get("stride")
    stride = _contiguous(shape) if stride is None else [_int(s, rows, f"{name}.stride") for s in stride]
    if len(stride) != len(shape):
        raise KeyCheckError(f"{name}: {len(shape)} dims and {len(stride)} strides")
    offset = _int(doc.get("storage_offset", 0), rows, f"{name}.storage_offset")
    extent = offset + (1 + sum((d - 1) * s for d, s in zip(shape, stride)) if all(shape) else 0)
    return torch.empty(extent, dtype=dtype, device="meta").as_strided(shape, stride, offset)


def materialize(args: dict, rows: int | None, first: int = _SERVED_BASE) -> dict:
    """The call `args` describe: each tensor document a placed meta tensor (an allocation a storage name, or each
    its own), an output dtype a torch dtype, a scalar as it is."""
    bases: dict[str, int] = {}
    call = {}
    for name, value in args.items():
        if is_tensor_doc(value):
            tensor = _meta(value, rows, name)
            if value.get("ptr") is not None:
                base = int(value["ptr"]) - tensor.storage_offset() * tensor.element_size()
            else:
                storage = value.get("storage") or f"\0{name}"
                if storage not in bases:
                    align = value.get("align")
                    if align is not None and (
                        not isinstance(align, int) or align <= 0 or align & (align - 1) or align >= _SPACING
                    ):
                        raise KeyCheckError(f"{name}.align: {align!r} is not a power of two")
                    bases[storage] = first + len(bases) * _SPACING + (align or 0)
                base = bases[storage] + _int(value.get("at", 0), rows, f"{name}.at")
            call[name] = Placed(tensor, base)
        elif isinstance(value, dict) and set(value) == {"torch_dtype"}:
            call[name] = _dtype(value["torch_dtype"], name)
        elif isinstance(value, dict) and set(value) == {"tuple"} and isinstance(value["tuple"], list):
            call[name] = tuple(value["tuple"])
        elif isinstance(value, dict):
            raise KeyCheckError(f"{name}: {value!r} is neither a tensor (shape and dtype) nor a value")
        else:
            call[name] = value
    return call


def _alignment(ptr: int) -> int:
    return min(ptr & -ptr, _ALIGN_CAP) if ptr else _ALIGN_CAP


def describe(value) -> str:
    """What the key reads of an argument."""
    import torch

    if isinstance(value, Placed):
        aligned = _alignment(value.data_ptr())
        return (
            f"{str(value.dtype).removeprefix('torch.')} {list(value.shape)} strides {list(value.stride())}"
            f"{' (contiguous)' if value.is_contiguous() else ''}, storage offset {value.storage_offset()}, "
            f"pointer {aligned}-byte aligned{' or more' if aligned == _ALIGN_CAP else ''}"
        )
    if isinstance(value, torch.dtype):
        return str(value)
    return f"{type(value).__name__} {value!r}"


# ---------------------------------------------------------------------------------------------------------------
# documents to groups


@dataclass
class Call:
    rows: int | None
    args: dict  # by the op's parameter names, as documented (tensors as documents)
    expect: tuple[str, ...]  # the verdicts it may get


@dataclass
class Group:
    label: str
    mode: str | None
    calls: list[Call] = field(default_factory=list)


def _picked(args: dict, name: str, where: str):
    """A captured argument by name, `NAME[i]` an item of a list."""
    base, _, index = name.partition("[")
    if base not in args:
        raise KeyCheckError(f"{where}: no argument {base!r} to take (it has {sorted(args)})")
    value = args[base]
    if index:
        try:
            value = value[int(index.rstrip("]"))]
        except (ValueError, IndexError, TypeError, KeyError):
            raise KeyCheckError(f"{where}: {name!r} is not an item of {base}") from None
    return value


def _changed(args: dict, changes: dict) -> dict:
    """`args` with a mode's changes: a tensor's fields merged into its own (null removes one), anything else
    replaced."""
    out = dict(args)
    for name, change in changes.items():
        if isinstance(change, dict) and isinstance(out.get(name), dict):
            merged = {**out[name], **change}
            out[name] = {k: v for k, v in merged.items() if v is not None}
        else:
            out[name] = change
    return out


def _expected(expect, default: tuple[str, ...], mode: str | None, where: str) -> tuple[str, ...]:
    """The verdicts a call may get: a verdict, a list of them, or either by mode; `default` where none is said."""
    if isinstance(expect, dict):
        unknown = set(expect) - set(MODES)
        if unknown:
            raise KeyCheckError(f"{where}: expect names {sorted(unknown)}, not a mode")
        if mode is None:
            raise KeyCheckError(f"{where}: expect by mode, and no argument changes by mode")
        expect = expect.get(mode)
    if expect is None:
        return default
    verdicts = (expect,) if isinstance(expect, str) else tuple(expect)
    unknown = [v for v in verdicts if v not in VERDICTS]
    if unknown or not verdicts:
        raise KeyCheckError(f"{where}: expect {expect!r}: each one of {', '.join(VERDICTS)}")
    return verdicts


def groups_of(
    document: dict,
    where: str,
    rename: dict[str, str],
    graph: dict,
    given: dict | None = None,
    expect: tuple[str, ...] = ("SERVED",),
) -> list[Group]:
    """A document's calls in groups: one a label (or a row count where calls give none), and a mode each where
    the document or the call changes an argument by mode; `given` set in every call (what the route adds to a
    captured function's arguments), `expect` the verdicts a call that names none may get."""
    if document.get("format", "fk-calls/1") != "fk-calls/1":
        raise KeyCheckError(f"{where}: format {document.get('format')!r}, not fk-calls/1")
    calls = document.get("calls")
    if not isinstance(calls, list) or not calls:
        raise KeyCheckError(f"{where}: no calls")
    rename = {**document.get("rename", {}), **rename}
    shared = document.get("args", {})
    modes = {m: {**document.get(m, {}), **(graph if m == "graph" else {})} for m in MODES}
    groups: dict[tuple[str, str | None], Group] = {}
    for i, call in enumerate(calls):
        here = f"{where}: call {i + 1}"
        rows = call.get("rows")
        label = str(call.get("label") or (f"rows {rows}" if rows is not None else f"call {i + 1}"))
        args = {**shared, **call.get("args", {})}
        args |= {param: _picked(args, name, here) for param, name in rename.items()}
        args |= given or {}
        changes = {m: {**modes[m], **call.get(m, {})} for m in MODES}
        variants = [(m, changes[m]) for m in MODES] if any(changes.values()) else [(None, {})]
        for mode, change in variants:
            group = groups.setdefault((label, mode), Group(label, mode))
            group.calls.append(
                Call(rows, _changed(args, change), _expected(call.get("expect"), expect, mode, here))
            )
    return list(groups.values())


def read_documents(paths: list[Path]) -> list[tuple[str, dict]]:
    """(where, document) of each file, a directory's *.json files sorted."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            found = sorted(path.glob("*.json"))
            if not found:
                raise KeyCheckError(f"{path}: no *.json document (a capture's <function>.<pid>.calls.json)")
            files += found
        elif path.suffix == ".pt":
            raise KeyCheckError(f"{path}: a capture's call file; give its *.calls.json (fk-calls/1)")
        else:
            files.append(path)
    documents = []
    for file in files:
        try:
            documents.append((str(file), json.loads(file.read_text())))
        except (OSError, ValueError) as e:
            raise KeyCheckError(f"{file}: {e}") from None
    return documents


# ---------------------------------------------------------------------------------------------------------------
# the table, a call's verdict


def table_of(contract, schemas: list, min_speedup: float):
    """The dispatch table a server builds of these schemas, on the meta device; a schema's name as its kernel."""
    from types import SimpleNamespace

    import torch

    from aklr.core.runtime.dispatch._dispatcher import DispatchTable

    runnables = [(s, SimpleNamespace(metadata=s.name), s.workloads) for s in schemas]
    return DispatchTable.from_schemas(contract, torch.device("meta"), runnables, min_speedup=min_speedup)


@contextlib.contextmanager
def eager():
    """Calls taken outside a graph capture: lookup asks the stream, and with no GPU HIP answers with an error."""
    import torch

    asked = torch.cuda.is_current_stream_capturing
    torch.cuda.is_current_stream_capturing = lambda: False
    try:
        yield
    finally:
        torch.cuda.is_current_stream_capturing = asked


def verdict(table, call: dict) -> tuple[str, str | None]:
    """(verdict, the schema serving it)."""
    from aklr.core.runtime.dispatch._dispatcher import FallbackReason

    _, _, runnable = table.lookup(dict(call))  # the key may write a view's rewrite into the call
    if isinstance(runnable, FallbackReason):
        return runnable.name, None
    return "SERVED", runnable.metadata


def built(contract, args: dict, rows: int | None, where: str) -> dict:
    """The call as the op's api hands it to dispatch: every parameter (the defaults of those left out), the
    documented ones materialized; other names are not read."""
    params = contract.api_params
    call = materialize({p.name: args[p.name] for p in params if p.name in args}, rows)
    missing = [p.name for p in params if p.is_required and p.name not in call]
    if missing:
        raise KeyCheckError(f"{where}: no {', '.join(missing)} (name each one, or --arg PARAM=NAME)")
    return {p.name: call[p.name] if p.name in call else p.default for p in params}


# ---------------------------------------------------------------------------------------------------------------
# changed calls the key must turn away


def changed_calls(contract, codec, call: Call) -> list[tuple[str, dict]]:
    """Two changes of `call` that the contract does not take: a tensor in a dtype it does not allow, and a tensor's
    shape (one ending in a dim of 1, a single value first, made 0-dim; else the first tensor with a dim added)."""
    import torch

    tensors = [n for n in contract.tensors() if is_tensor_doc(call.args.get(n))]
    if not tensors:
        return []
    out = []
    first = tensors[0]
    allowed = set(codec.primary_storage_dtypes[first])
    other = next(d for d in _OTHER_DTYPES if getattr(torch, d) not in allowed)
    out.append((f"{first} as {other}", {**call.args, first: {**call.args[first], "dtype": other}}))
    shapes = {n: [_int(d, call.rows, n) for d in call.args[n]["shape"]] for n in tensors}
    squeezable = {n for n, s in contract.tensors().items() if s.can_squeeze}
    ones = [n for n in tensors if shapes[n] and shapes[n][-1] == 1 and n not in squeezable]
    ones.sort(key=lambda n: _product(shapes[n]) != 1)
    if ones:
        name = ones[0]
        doc = {**call.args[name], "shape": [], "stride": []}
        out.append((f"{name} {shapes[name]} as 0-dim", {**call.args, name: doc}))
    else:
        doc = call.args[first]
        stride = doc.get("stride")
        stride = _contiguous(shapes[first]) if stride is None else [_int(s, call.rows, first) for s in stride]
        doc = {**doc, "shape": [*shapes[first], 1], "stride": [*stride, 1]}
        out.append((f"{first} {shapes[first]} with a dim of 1 added", {**call.args, first: doc}))
    return out


def _product(dims: list[int]) -> int:
    n = 1
    for d in dims:
        n *= d
    return n


# ---------------------------------------------------------------------------------------------------------------
# which argument an out_of_contract call is turned away for


def _sizes(contract, codec, call: dict, point):
    """`point` at the call's own sizes: each int axis read off the tensors that carry it unchanged (the value most
    of them give), where the contract's bounds hold it."""
    variant = contract.layout_variants.by_name[point.layout_variant_name]
    ints = {n for n, a in contract.axes.items() if a.kind == "int"}
    votes: dict[str, Counter] = defaultdict(Counter)
    for name, spec in contract.tensors().items():
        value = call.get(name)
        if not isinstance(value, Placed):
            continue
        (shape,) = spec.shape_cases(point.attrs)
        names = tuple(f"d{i}" for i in range(len(shape)))
        stored = tuple(variant.layout_of(name).storage_shape(names))
        forms = [shape, shape[:-1]] if spec.can_squeeze and shape and shape[-1] == 1 else [shape]
        form = next((f for f in forms if len(f) == value.dim()), None)
        if form is None:
            continue
        for i, d in enumerate(form):
            kept = len(stored) == len(shape) and stored[i] == names[i]
            packed = name in codec.packed_tensors and i == len(shape) - 1
            if isinstance(d, str) and d in ints and kept and not packed:
                votes[d][int(value.shape[i])] += 1
    axes = dict(point.axes)
    for axis, counter in votes.items():
        size, a = counter.most_common(1)[0][0], contract.axes[axis]
        if a.lo <= size <= a.hi and size % a.multiple_of == 0:
            axes[axis] = size
    return point.model_copy(update={"axes": axes})


def standin(contract, point, scalars: dict, call: dict) -> dict:
    """A call the contract takes at `point`: each tensor fresh, contiguous in its layout's stored form, at an
    address of its own; the workload's scalars, the point's attrs and layout facts; an allocated output None."""
    import torch

    from aklr.core.contract.semantics import DType, torch_dtypes
    from aklr.core.contract.spec import ScalarSpec, TensorSpec

    variant = contract.layout_variants.by_name[point.layout_variant_name]
    attrs = {a.param_name: n for n, a in contract.attrs.items() if a.param_name}
    dtype_params = {s.dtype.param_name: o for o, s in contract.outputs.items() if s.dtype.param_name}
    facts = {f.location.param_name(f.name): f.expected_value for f in variant.detect_facts}
    out: dict[str, Any] = {}
    for p in contract.api_params:
        name = p.name
        spec = contract.inputs.get(name) or contract.outputs.get(name)
        if isinstance(spec, TensorSpec):
            dtype = point.dtypes[name]
            if dtype is None or (name in contract.outputs and name not in contract.required_outputs):
                out[name] = None
                continue
            storage = torch_dtypes(DType(dtype))[0]
            tensor = torch.empty(contract.dtype_storage_shape_of(name, point), dtype=storage, device="meta")
            try:
                tensor = variant.layout_of(name).encode(tensor)
            except Exception:  # noqa: BLE001 -- a layout that cannot encode on meta: its stored shape, contiguous
                tensor = torch.empty(contract.storage_shape_of(name, point), dtype=storage, device="meta")
            out[name] = Placed(tensor, _STANDIN_BASE + len(out) * _SPACING)
        elif isinstance(spec, ScalarSpec):
            out[name] = scalars.get(name, p.default)
        elif name in attrs:
            out[name] = point.attrs[attrs[name]]
        elif name in facts:
            out[name] = facts[name]
        elif name in dtype_params:
            dtype = point.dtypes[dtype_params[name]]
            out[name] = None if dtype is None else torch_dtypes(DType(dtype))[0]
        else:  # an ignored parameter
            out[name] = call.get(name)
    for fact in variant.detect_facts:
        fact.location.set_on_tensor(out, fact.name, fact.expected_value)
    return out


def _number(x):
    return int(x) if isinstance(x, float) and x.is_integer() and abs(x) < 1 << 53 else x


def wanted(contract, name: str, value, variant: str) -> str:
    """What the contract takes for `name`, as the stand-in in layout variant `variant` holds it."""
    from aklr.core.contract.spec import ScalarSpec, TensorSpec

    spec = contract.inputs.get(name) or contract.outputs.get(name)
    if isinstance(spec, TensorSpec) and isinstance(value, Placed):
        dtypes = "|".join(d.value for d in contract.dtypes_of(name))
        layout = contract.layout_variants.by_name[variant].layout_of(name).kind
        text = f"{dtypes} {list(value.shape)} strides {list(value.stride())} ({layout}), a 16-byte aligned pointer"
        if name in contract.mutable_inputs or name in contract.outputs:
            text += ", no byte shared with another tensor"
        return text
    if isinstance(spec, ScalarSpec):
        parts = [spec.dtype.value]
        if spec.values is not None:
            parts.append(f"one of {[_number(v) for v in spec.values]}")
        if spec.interval is not None:
            parts.append(f"in [{_number(spec.interval[0])}, {_number(spec.interval[1])}]")
        return " ".join(parts)
    attr = next((a for a in contract.attrs.values() if a.param_name == name), None)
    if attr is not None:
        return f"one of {list(attr.values)}"
    facts = [
        (n, f.expected_value)
        for n, v in contract.layout_variants.by_name.items()
        for f in v.detect_facts
        if f.location.param_name(f.name) == name
    ]
    if facts:
        return "a layout variant's: " + ", ".join(f"{value!r} ({n})" for n, value in facts)
    return describe(value)


def overlaps(contract, call: dict) -> list[str]:
    """Each tensor the kernel writes that shares bytes with another tensor of the call."""
    written = [*contract.mutable_inputs, *contract.outputs]
    out = []
    for w in written:
        a = call.get(w)
        if not isinstance(a, Placed):
            continue
        for other in contract.tensors():
            b = call.get(other)
            if (
                other == w
                or not isinstance(b, Placed)
                or (other in written and written.index(other) < written.index(w))
            ):
                continue
            p, q = a.data_ptr(), b.data_ptr()
            if p < q + b.nbytes and q < p + a.nbytes:
                out.append(
                    f"{w} ({a.nbytes} bytes) shares bytes with {other} ({b.nbytes} bytes, {q - p:+d} from it)"
                )
    return out


def localize(contract, codec, schemas: list, table, call: dict) -> list[str]:
    """Why the key turns `call` away, argument by argument (the module's docstring)."""
    params = [p.name for p in contract.api_params if p.name not in contract.ignored_params]
    best = None
    tried = 0
    for schema in schemas:
        for workload in schema.workloads[:_STANDINS]:
            point = schema.point(workload.axes)
            for at in (_sizes(contract, codec, call, point), point):
                good = standin(contract, at, dict(workload.scalars), call)
                if verdict(table, good)[0] == REJECTED:
                    continue
                tried += 1
                refused = [n for n in params if verdict(table, {**good, n: call[n]})[0] == REJECTED]
                if refused and (best is None or len(refused) < len(best[0])):
                    best = (refused, good, at.layout_variant_name)
                if not refused:  # each argument alone is taken here: what is left is between them
                    break
    if best is not None:
        refused, good, variant = best
        return [
            f"{n}: {describe(call[n])}; the contract takes {wanted(contract, n, good[n], variant)}"
            for n in refused
        ]
    lines = overlaps(contract, call)
    if lines:
        return lines
    if not tried:
        return [
            "no stand-in call of the schemas' workloads is taken by the key: the schemas and the contract disagree"
        ]
    constraints = "; ".join(contract.constraints) or "none"
    return [
        "each argument alone is taken: a relation between them (the sizes the tensors share, the contract's "
        f"constraints: {constraints}); --key-source prints the key"
    ]


# ---------------------------------------------------------------------------------------------------------------
# the check


@dataclass
class Result:
    group: Group
    verdicts: list[str]
    served_by: list[str | None]
    changed: list[tuple[str, str]]  # (what changed, its verdict)
    findings: list[str]

    @property
    def as_expected(self) -> bool:
        return all(v in c.expect for v, c in zip(self.verdicts, self.group.calls, strict=True))

    @property
    def unchecked(self) -> list[str]:
        return [what for what, v in self.changed if v != REJECTED]


def check_group(contract, codec, schemas: list, table, group: Group) -> Result:
    verdicts, served_by = [], []
    found: dict[
        str, list[int]
    ] = {}  # a finding -> the calls it is of (a capture's calls of a row count alike)
    first_taken = None
    where = f"{group.label}{f' ({group.mode})' if group.mode else ''}"
    for i, c in enumerate(group.calls):
        call = built(contract, c.args, c.rows, where)
        v, by = verdict(table, call)
        verdicts.append(v)
        served_by.append(by)
        if v == REJECTED:
            for line in localize(contract, codec, schemas, table, call):
                found.setdefault(line, []).append(i + 1)
        elif first_taken is None:
            first_taken = c
    several = len(group.calls) > 1
    findings = [
        f"call{'s' * (len(calls) > 1)} {', '.join(map(str, calls))}: {line}" if several else line
        for line, calls in found.items()
    ]
    changed = []
    if first_taken is not None:
        for what, args in changed_calls(contract, codec, first_taken):
            changed.append((what, verdict(table, built(contract, args, first_taken.rows, where))[0]))
    return Result(group, verdicts, served_by, changed, findings)


def _counted(values: list[str]) -> str:
    counts = Counter(values)
    if len(counts) == 1:
        (value,) = counts
        return value if len(values) == 1 else f"{value} x{len(values)}"
    return ", ".join(f"{v} x{n}" for v, n in counts.items())


def report(results: list[Result], several_schemas: bool) -> list[str]:
    """A line a group (its verdict, the expected one, the changed calls' verdicts), its findings under it."""
    head = ("group", "mode", "verdict", "expected", "changed calls (each must be OUT_OF_CONTRACT)")
    rows = []
    for r in results:
        shown = [
            f"{v} ({by})" if several_schemas and by else v
            for v, by in zip(r.verdicts, r.served_by, strict=True)
        ]
        changed = "; ".join(f"{what}: {'rejected' if v == REJECTED else v + ' (!)'}" for what, v in r.changed)
        rows.append(
            (
                r.group.label,
                r.group.mode or "-",
                _counted(shown) + ("" if r.as_expected else " (!)"),
                _counted(["|".join(c.expect) for c in r.group.calls]),
                changed or "- (the key takes no call of the group)",
            )
        )
    widths = [max(len(row[i]) for row in (head, *rows)) for i in range(4)]

    def line(row) -> str:
        return "  ".join(cell.ljust(w) for cell, w in zip(row[:4], widths, strict=True)) + "  " + row[4]

    lines = [line(head)]
    for r, row in zip(results, rows, strict=True):
        lines.append(line(row))
        lines += [f"    {f}" for f in r.findings]
        lines += [f"    the key does not check this: {what} is {v}" for what, v in r.changed if v != REJECTED]
    return lines


def check(contract, schemas: list, groups: list[Group], *, min_speedup: float) -> tuple[int, list[str]]:
    """(exit code, lines) of the groups against the schemas' table."""
    from aklr.core.contract.fastkey import FastKeyCodec

    codec = FastKeyCodec.from_contract(contract)
    table = table_of(contract, schemas, min_speedup)
    with eager():
        results = [check_group(contract, codec, schemas, table, g) for g in groups]
    lines = report(results, len(schemas) > 1)
    off = [
        f"{r.group.label}{' ' + r.group.mode if r.group.mode else ''}" for r in results if not r.as_expected
    ]
    unchecked = sum(len(r.unchecked) for r in results)
    changed = sum(len(r.changed) for r in results)
    if off or unchecked:
        which = f" ({', '.join(off)})" if off else ""
        lines.append(
            f"KEY_CHECK FAIL: {len(off)} of {len(results)} groups not as expected{which}; "
            f"{unchecked} of {changed} changed calls taken by the key"
        )
        return 1, lines
    lines.append(f"KEY_CHECK OK: {len(results)} groups as expected, {changed} changed calls turned away")
    return 0, lines


def load_schemas(paths: list[Path], registry) -> tuple[Any, list, list[str]]:
    """(contract, schemas with kernel sources, notes): every schema file under the paths, of one contract."""
    files: list[Path] = []
    for path in paths:
        files += sorted(path.rglob("*.json")) if path.is_dir() else [path]
    schemas, errors = [], []
    for file in files:
        try:
            schemas.append(registry.parse_schema(file.read_bytes(), str(file)))
        except (OSError, ValueError) as e:
            errors.append(str(e))
    if errors:
        raise KeyCheckError("\n".join(errors))
    if not schemas:
        raise KeyCheckError(f"no schema file under {', '.join(map(str, paths))}")
    ids = sorted({s.contract_id for s in schemas})
    if len(ids) > 1:
        raise KeyCheckError(f"schemas of several contracts: {ids}; give one op's")
    contract = registry.get(ids[0])
    # a definition declares a scenario and serves nothing: a server leaves it out
    served = [s for s in schemas if s.kernel is not None and s.kernel.sources]
    left = len(schemas) - len(served)
    notes = [f"{left} definitions (no kernel sources) left out, as a server leaves them"] if left else []
    return contract, served, notes


def _pairs(items: list[str], what: str, parse) -> dict:
    out = {}
    for item in items:
        name, eq, value = item.partition("=")
        if not eq or not name:
            raise KeyCheckError(f"{what} {item!r}: not NAME=VALUE")
        out[name] = parse(value)
    return out


def _json_or_text(text: str):
    try:
        return json.loads(text)
    except ValueError:
        return text


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--schema",
        action="append",
        type=Path,
        required=True,
        help="a schema file of the op, or a directory of them (its impls/, a measured copy's): repeatable",
    )
    p.add_argument(
        "--calls",
        action="append",
        type=Path,
        required=True,
        help="an fk-calls/1 document of the served calls (a capture's *.calls.json, or written by hand), or a "
        "directory of them: repeatable",
    )
    p.add_argument(
        "--arg",
        action="append",
        default=[],
        metavar="PARAM=NAME",
        help="the op's parameter PARAM is the captured argument NAME (NAME[i]: an item of a list)",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="PARAM=JSON",
        help="PARAM's value in every call (what the route adds to a captured function's arguments: a layout "
        "fact, an attr)",
    )
    p.add_argument(
        "--graph",
        action="append",
        default=[],
        metavar="PARAM=JSON",
        help="PARAM's value in graph mode, every call (a tensor's fields merged): each call then checked in both "
        "modes",
    )
    p.add_argument(
        "--expect",
        default="SERVED",
        metavar="VERDICT[,VERDICT]",
        help="the verdicts a call that names none may get (default SERVED; a capture's eager calls at rows no "
        "schema lists: SERVED,NO_WORKLOAD)",
    )
    p.add_argument(
        "--min-speedup",
        type=float,
        default=None,
        help="the least speedup a workload is served at (default: the server's, AKLR_MIN_SPEEDUP's)",
    )
    p.add_argument(
        "--key-source", action="store_true", help="print the dispatch key's generated source first"
    )


@contextlib.contextmanager
def _key_source(lines: list[str]):
    """The generated fast_key's source into `lines`, while the table is built."""
    import aklr.core.contract.fastkey._generator as generator

    made = generator.compile_closure

    def compiled(module, name, scope, origin):
        if name == "fast_key":
            lines.append(ast.unparse(module))
        return made(module, name, scope, origin)

    generator.compile_closure = compiled
    try:
        yield
    finally:
        generator.compile_closure = made


def _notes(contract, document: dict, where: str, rename: dict, given: dict) -> list[str]:
    """What a document holds that is not read: a hand-written one's names the op does not take (a capture's are
    the framework function's), a capture's tensors without strides (one made before they were recorded)."""
    calls = document.get("calls", [])
    if "function" in document:
        bare = any(is_tensor_doc(v) and "stride" not in v for c in calls for v in c.get("args", {}).values())
        return [f"{where}: tensors without strides (an older capture): taken contiguous"] if bare else []
    named = {n for c in calls for n in {**document.get("args", {}), **c.get("args", {})}}
    taken = (
        {p.name for p in contract.api_params} | {n.partition("[")[0] for n in rename.values()} | set(given)
    )
    extra = sorted(named - taken)
    return [f"{where}: not parameters of the op, not read: {', '.join(extra)}"] if extra else []


def main(argv=None, registry=None) -> int:
    p = argparse.ArgumentParser(prog="fuse_kernel key-check", description=__doc__.splitlines()[0])
    add_arguments(p)
    args = p.parse_args(argv)
    try:
        if registry is None:
            from aklr.core.contract.registry import ContractRegistry

            registry = ContractRegistry.default()
        if args.min_speedup is None:
            from aklr.core.platform import env

            args.min_speedup = env.AKLR_MIN_SPEEDUP
        contract, schemas, notes = load_schemas(args.schema, registry)
        rename = _pairs(args.arg, "--arg", str)
        graph = _pairs(args.graph, "--graph", _json_or_text)
        given = _pairs(args.set, "--set", _json_or_text)
        expect = _expected(args.expect.split(","), (), None, "--expect")
        groups = []
        for where, document in read_documents(args.calls):
            named = document.get("contract")
            if named is not None and named != contract.contract_id:
                raise KeyCheckError(f"{where}: calls of {named}, the schemas are {contract.contract_id}'s")
            notes += _notes(contract, document, where, {**document.get("rename", {}), **rename}, given)
            groups += groups_of(document, where, rename, graph, given, expect)
        source: list[str] = []
        with _key_source(source) if args.key_source else contextlib.nullcontext():
            code, lines = check(contract, schemas, groups, min_speedup=args.min_speedup)
    except KeyCheckError as e:
        print(f"key-check: {e}", file=sys.stderr)
        return 2
    workloads = sum(len(s.workloads) for s in schemas)
    print(
        f"{contract.contract_id}: {len(schemas)} schema{'s' * (len(schemas) != 1)} ({workloads} workloads), "
        f"min speedup {args.min_speedup}; {len(groups)} groups"
    )
    for note in notes:
        print(f"  note: {note}")
    for text in source:
        print(text)
    if lines and any("tensors without strides" in n for n in notes):
        # an older capture's tensors are taken contiguous: a verdict on strides, offsets or alignment is the
        # check's guess, not serving's (a K page split from a [B, H, N, 2*hs] cache read as dense, turned away)
        lines[-1] += (
            "; strides, offsets and addresses not captured, taken contiguous: no verdict on them holds"
        )
    for line in lines:
        print(line)
    return code

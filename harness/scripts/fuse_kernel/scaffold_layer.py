"""`scaffold --whole-layer SPEC`: the op package of one whole-layer launch, and its kernel's templates.

A whole-layer launch (several stages, sums over the TP group inside it, state between launches) is one op a launch
(whole_layer.md, the order of work, step 4). Its spec lists the launch's parameters in the launch's order, each of
one kind:

- `weight` and `input`: the contract's inputs (a weight's lifetime is the model's; an input may be `mutable`, a
  cache the launch writes, or `optional`, an input some layers do not pass, or `shared`, the same on every rank);
- `scalar`: a value the launch reads at run time (an epsilon);
- `output`: what the launch writes;
- `runtime`: what the kernel keeps per rank between launches and AKLR's contract never sees: its scratch, the
  epoch its hand-offs are tagged with, the peer memory its sums go through, the rank. Each comes from the kernel's
  `runtime.py`.

What the launch is built for and varies by layer (the build key's fields: the TP size, a layer kind) are attrs, a
schema each value; the TP size is the contract's `ranks` where the launch sums over the group. The spec, JSON:

    {"framework": "vllm", "package": "models/toyformer/toy_k2",   # under aklr/plugins/<framework>/
     "contract": "vllm_toy_k2", "description": "...", "versions": ["9.9.1"],
     "caller": "<the framework function that calls the launch's method>",   # for the route's TODO
     "target": "<the framework method that runs the launch once a layer>",
     "ranks": "tp_size",                                    # or null: one rank
     "axes": {"n_tokens": {"doc": "...", "lo": 1, "hi": 64, "var": true}, ...},   # as scaffold's
     "build_key": {"tp_size": {"doc": "...", "values": [2, 4], "abbrev": "tp"}, "ratio": {...}},
     "constraints": ["..."],
     "launch": {"build": "layer.build_k2",                  # the kernel directory's module.function
                "with": "launch.run_compiled",              # how a built launcher is called (default: called)
                "params": [{"name": "x", "kind": "input", "doc": "...", "shape": ["n_tokens", "hidden"],
                            "dtype": "bfloat16", "arg": "x.data_ptr()"},   # "arg": what the launch takes
                           {"name": "cache", "kind": "input", "mutable": true, "bound": {"sqnr": 40}, ...},
                           {"name": "eps", "kind": "scalar", "doc": "...", "dtype": "float32", "default": 1e-6},
                           {"name": "out", "kind": "output", ...},
                           {"name": "scratch", "kind": "runtime", "runtime": "scratch"},
                           {"name": "epoch", "kind": "runtime", "runtime": "epoch"}, ...]},
     "points": [{"axes": {...}, "attrs": {...}, "layout_variant": "vllm"}],   # optional: a schema a point
     "rows": [6, 12]}                                                       # (layout default row_major)

A tensor's `bound` is `tolerance` (the default), a bound of aklr.core.contract.semantics by name, or
{"sqnr": dB}; its distribution FiniteDistribution, or LogUniformDistribution with "log_uniform": [lo, hi].

Written: the package (contract.py with attrs, scalars, mutable and optional inputs and ranks; reference.py and
baseline.py as DistOpReference and DistOpBaseline stubs; api.py, the api function and where the route goes, not
the route) and, in the kernel directory, kernel.py (the entry: the build cached a build key, the launch on the
call's tensors and the runtime's) and runtime.py (functools.cache'd scratch, the epoch words the launch moves on
the device, a symmetric peer buffer whose handshake runs over torch.distributed's default group).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import textwrap
from pathlib import Path

from .scaffold import (
    _LICENSE,
    FRAMEWORK_CALL,
    SpecError,
    _axis,
    _class_name,
    _dtype,
    _guarded,
    _q,
    _todo_lines,
    _variants,
)

_KINDS = ("weight", "input", "scalar", "output", "runtime")
_RUNTIME_ARGS = {
    "scratch": "scratch",
    "epoch": "state.epoch",
    "peers": "state.peers.addresses",
    "peer_local": "state.peers.local",
    "rank": "state.rank",
}


def _params(spec: dict) -> dict[str, list[dict]]:
    by_kind: dict[str, list[dict]] = {k: [] for k in _KINDS}
    seen = set()
    for p in spec["launch"]["params"]:
        if p.get("kind") not in _KINDS:
            raise SpecError(f"launch param {p.get('name')!r}: kind {p.get('kind')!r} is not one of {_KINDS}")
        if p["name"] in seen:
            raise SpecError(f"launch param {p['name']!r} twice")
        seen.add(p["name"])
        if p["kind"] in ("weight", "input", "output") and not {"doc", "shape", "dtype"} <= set(p):
            raise SpecError(f"{p['name']}: a tensor has doc, shape and dtype")
        if p["kind"] == "scalar" and not {"doc", "dtype"} <= set(p):
            raise SpecError(f"{p['name']}: a scalar has doc and dtype")
        if p["kind"] == "runtime" and "arg" not in p and p.get("runtime") not in _RUNTIME_ARGS:
            raise SpecError(
                f"{p['name']}: a runtime param is one of {sorted(_RUNTIME_ARGS)} (`runtime`), or gives its `arg`"
            )
        by_kind[p["kind"]].append(p)
    if not by_kind["output"]:
        raise SpecError("the launch has no output")
    attrs = spec.get("build_key") or {}
    clash = seen & set(attrs)
    if clash:
        raise SpecError(f"{sorted(clash)}: a launch param and a build key field at once")
    ranks = spec.get("ranks")
    if ranks and (
        ranks not in attrs
        or not all(isinstance(v, int) and not isinstance(v, bool) and v >= 1 for v in attrs[ranks]["values"])
    ):
        raise SpecError(f"ranks {ranks!r} is not a build key field of positive ints")
    return by_kind


def _bound(p: dict, imports: set[str]) -> str:
    bound = p.get("bound", "tolerance")
    if bound == "tolerance":
        imports.add("tolerance")
        return f"tolerance({_dtype(p['dtype'])})"
    if isinstance(bound, dict) and "sqnr" in bound:
        imports.add("SqnrBound")
        return f"SqnrBound(min_sqnr_db={float(bound['sqnr'])!r})"
    if isinstance(bound, str):
        imports.add(bound)
        return bound
    raise SpecError(f"{p['name']}: bound {bound!r} is tolerance, a bound's name or {{'sqnr': dB}}")


def _tensor(p: dict, imports: set[str]) -> str:
    lines = [
        f'"{p["name"]}": TensorSpec(',
        f"    description={_q(p['doc'])},",
        f"    shape={_q(tuple(p['shape']))},",
        f"    dtype=DTypeSpec(any_of=({_dtype(p['dtype'])},)),",
    ]
    if p["kind"] == "output":
        lines.append(f"    error_bounds={_bound(p, imports)},")
        return "\n".join(lines + ["),"])
    if "log_uniform" in p:
        lo, hi = p["log_uniform"]
        imports.add("LogUniformDistribution")
        lines.append(f'    distribution=LogUniformDistribution(log2_lo="{lo}", log2_hi="{hi}"),')
    else:
        imports.add("FiniteDistribution")
        lines.append("    distribution=FiniteDistribution(),")
    if p["kind"] == "weight":
        lines.append('    lifetime="weight",')
    if p.get("optional"):
        lines.append(f'    present_when="has_{p["name"]}",')
    if p.get("mutable"):
        lines.append("    mutable=True,")
        lines.append(f"    error_bounds={_bound(p, imports)},")
    if p.get("shared"):
        lines.append("    shared=True,")
    return "\n".join(lines + ["),"])


def _scalar(p: dict) -> str:
    lines = [
        f'"{p["name"]}": ScalarSpec(',
        f"    description={_q(p['doc'])},",
        f"    dtype={_dtype(p['dtype'])},",
    ]
    if "interval" in p:
        lo, hi = (float(v) for v in p["interval"])
        if p["dtype"] == "float32":  # a workload holds the value as float32 holds it: the interval takes both
            lo, hi = min(lo, _float32(lo)), max(hi, _float32(hi))
        lines.append(f"    interval=({lo!r}, {hi!r}),")
    if "values" in p:
        lines.append(f"    values={tuple(p['values'])!r},")
    if "default" in p:
        lines.append(f"    default={p['default']!r},")
    return "\n".join(lines + ["),"])


_PROSE = {"vllm": "vLLM", "sglang": "SGLang"}


def _doc(text: str, indent: int = 0, width: int = 110) -> str:
    """A one-paragraph docstring's text, its opening quotes at `indent` columns, wrapped at `width`."""
    lines = textwrap.wrap(
        text,
        width,
        initial_indent=" " * (indent + 3),
        subsequent_indent=" " * indent,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return "\n".join([lines[0][indent + 3 :], *lines[1:]])


def _string(text: str, indent: int, width: int = 110) -> str:
    """A string literal, as parenthesized pieces past `width` columns."""
    if indent + len(_q(text)) <= width:
        return _q(text)
    pieces = textwrap.wrap(text, width - indent - 6, drop_whitespace=False, break_long_words=False)
    inner = "\n".join(" " * (indent + 4) + _q(piece) for piece in pieces)
    return f"(\n{inner}\n{' ' * indent})"


def _import_order(names) -> list[str]:
    """isort's order (ruff's): constants, classes, then the rest, each case-insensitively."""
    return sorted(
        names, key=lambda n: (0 if n.isupper() and len(n) > 1 else 1 if n[:1].isupper() else 2, n.lower())
    )


def _float32(value: float) -> float:
    import struct

    return struct.unpack("f", struct.pack("f", value))[0]


def _attr(name: str, a: dict) -> str:
    values = ", ".join(repr(v) for v in a["values"])
    abbrev = f", abbrev={_q(a['abbrev'])}" if a.get("abbrev") else ""
    return (
        f'"{name}": attr({_q(a["doc"])}, {values}, default={a["values"][0]!r}, param_name="{name}"{abbrev}),'
    )


def api_params(spec: dict) -> list[tuple[str, str | None]]:
    """The api function's parameters in AKLR's order (OpContract.api_params): (name, default source or None for
    a required one). The kernel's `run` takes the same names."""
    by_kind = _params(spec)
    inputs = [p for p in spec["launch"]["params"] if p["kind"] in ("weight", "input", "scalar")]
    # required: a tensor that is not optional, a scalar without a default (whose api default may be None alone)
    required = [
        p["name"] for p in inputs if not p.get("optional") and (p["kind"] != "scalar" or "default" not in p)
    ]
    optional = [(p["name"], repr(p.get("default"))) for p in inputs if p["name"] not in required]
    attrs = [(name, repr(a["values"][0])) for name, a in (spec.get("build_key") or {}).items()]
    outputs = [(p["name"], "None") for p in by_kind["output"]]
    return [(n, None) for n in required] + attrs + optional + outputs


def render(spec: dict) -> dict[str, str]:
    """The package's files by path relative to the checkout."""
    for key in ("framework", "package", "contract", "description", "versions", "target", "axes", "launch"):
        if key not in spec:
            raise SpecError(f"the spec has no {key!r}")
    framework, contract = spec["framework"], spec["contract"]
    if framework not in ("sglang", "vllm"):
        raise SpecError(f"framework {framework!r} is not sglang or vllm")
    by_kind = _params(spec)
    package = f"aklr/plugins/{framework}/{spec['package']}"
    module = package.replace("/", ".")
    op_type = spec["package"].rsplit("/", 1)[-1]
    constant = contract.upper()
    reference, baseline = _class_name(contract, "Reference"), _class_name(contract, "Baseline")
    ranks = spec.get("ranks")
    attrs = dict(spec.get("build_key") or {})
    semantics: set[str] = {"DType"}
    inputs = []
    for p in spec["launch"]["params"]:
        if p["kind"] in ("weight", "input"):
            inputs.append(_tensor(p, semantics))
            if p.get("optional"):
                attrs[f"has_{p['name']}"] = None
        elif p["kind"] == "scalar":
            inputs.append(_scalar(p))
    outputs = [_tensor(p, semantics) for p in by_kind["output"]]
    attr_lines = []
    for name, a in attrs.items():
        if a is None:  # an optional input's presence
            optional = name.removeprefix("has_")
            attr_lines.append(f'"{name}": attr("Whether {optional} is passed.", False, True, default=False),')
        else:
            attr_lines.append(_attr(name, a))
    variants = _variants(spec, semantics)
    spec_names = {"DTypeSpec", "LayoutVariant", "LayoutVariantsSpec", "TensorSpec", "attr", "axis"}
    if any("derived" in a for a in spec["axes"].values()):
        spec_names.add("derived_axis")
    if "LayoutFact" in semantics:
        spec_names.add("LayoutFact")
        semantics.discard("LayoutFact")
    if by_kind["scalar"]:
        spec_names.add("ScalarSpec")
    determinism = spec.get("determinism", "bounded")
    compare = ""
    if determinism == "bounded":
        spec_names |= {"CompareSpec", "DeterminismLevel"}
        compare = "    # bounded: the launch's sums run in the order its workgroups finish\n    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),\n"
    constraints = "".join(f"        {_q(c)},\n" for c in spec.get("constraints") or [])
    title = spec["description"].split(". ", 1)[0].rstrip(".")
    prose = _PROSE.get(framework, framework)
    method = spec["target"].rsplit(".", 1)[-1]
    head = _doc(
        f"{title}: one launch of {prose}'s whole-layer kernel ({spec['target']}), as one op"
        + (", which every rank of the TP group calls together." if ranks else "."),
    )
    contract_py = f'''{_LICENSE}
"""{head}"""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    {("," + chr(10) + "    ").join(_import_order(semantics))},
)
from aklr.core.contract.spec import (
    {("," + chr(10) + "    ").join(_import_order(spec_names))},
)
from {module}.baseline import {baseline}
from {module}.reference import {reference}

__all__ = ["CONTRACTS", "{constant}"]

{constant} = OpContract(
    contract_id="{contract}@1.0",
    description={_string(spec["description"], 4)},
    op_type="{op_type}",
    axes={{
{textwrap.indent(chr(10).join(_axis(n, a) for n, a in spec["axes"].items()), " " * 8)}
    }},
    attrs={{
{textwrap.indent(chr(10).join(attr_lines), " " * 8)}
    }},
    constraints=(
{constraints}    ),
    inputs={{
{textwrap.indent(chr(10).join(inputs), " " * 8)}
    }},
    outputs={{
{textwrap.indent(chr(10).join(outputs), " " * 8)}
    }},
    layout_variants={textwrap.indent(variants, "    ").lstrip()},
{compare}{f'    ranks="{ranks}",{chr(10)}' if ranks else ""}    reference={reference}(),
    baseline={baseline}(),
)

CONTRACTS = ({constant},)
'''
    params = api_params(spec)
    signature = ", ".join(n if d is None else f"{n}={d}" for n, d in params)
    out = by_kind["output"][0]["name"]
    outs = ", ".join(f'"{p["name"]}": ...' for p in by_kind["output"])
    if ranks:
        reference_py = f'''{_LICENSE}
"""{contract} from its arithmetic: every rank's call composed in torch, in float32, the group's sums in rank
order."""

from aklr.core.contract.reference import DistOpReference

__all__ = ["{reference}"]


class {reference}(DistOpReference):
    def reference(self, calls, rank):
        """Rank ``rank``'s outputs, and the mutable inputs it writes, from every rank's call in ``calls`` (rank
        order, every tensor on the calling rank's device). Compose the references of the ops the framework runs
        over the stretch, in its order and at its rounding points; a sum over the group adds the ranks' partials in
        rank order, in float32, rounded once. Where the launch splits work the framework replicates, take each
        share from its rank's call. Check on the CPU that one rank's result equals the composition bit for bit
        before any GPU time (fuse-kernel's whole_layer.md, step 6). Each output in the dtype the contract
        declares; no tensor of ``calls`` written."""
        raise NotImplementedError("compose {contract}'s reference")  # return {{{outs}}}
'''
        base_class, base_import = "DistOpBaseline", "DistOpBaseline"
    else:
        reference_py = f'''{_LICENSE}
"""{contract} from its arithmetic, in torch, in float32."""

from aklr.core.contract.reference import OpReference

__all__ = ["{reference}"]


class {reference}(OpReference):
    def reference(self, *, {", ".join(n for n, _ in params)}, **_):
        """The right answer from the math: the references of the ops the framework runs over the stretch, in its
        order and at its rounding points. Each output in the dtype the contract declares."""
        raise NotImplementedError("compose {contract}'s reference")  # return {{{outs}}}
'''
        base_class, base_import = "OpBaseline", "OpBaseline"
    setup = (
        '''
    def setup(self):
        """The framework's process groups over torch.distributed's default group, every rank's, before its
        first call: the framework's own launch sums through its own peer memory and group."""
'''
        if ranks
        else ""
    )
    baseline_doc = _doc(
        f"{prose}'s own launch on the call's tensors ({spec['target']}): the same build, the same arguments in "
        "the same order, its own scratch, epoch and peer memory, nothing reimplemented; the framework imported "
        "inside this method (a failed import says the baseline is unavailable); NotImplementedError for a call it "
        "does not serve so (a build it never makes). Timed inside a CUDA graph: capturable.",
        8,
    )
    call_lines, todos, imports = _framework_launch(spec, by_kind)
    body = "\n".join(f"        {line}" for line in call_lines)
    baseline_py = f'''{_LICENSE}
"""What {prose} runs for the launch today: its own whole-layer kernel's launch, call for call."""

from aklr.core.contract.baseline import {base_import}

__all__ = ["{baseline}"]


class {baseline}({base_class}):
{FRAMEWORK_CALL}{setup}
    def baseline(self, *, {signature}):
        """{baseline_doc}"""
{_guarded(imports, spec)}{_todo_lines(todos)}{body}
'''
    versions = ", ".join(f'"{v}"' for v in spec["versions"])
    hook = "vllm_route" if framework == "vllm" else "sglang_route"
    route = (
        f'@{hook}(\n#         "{spec.get("caller", "<caller>")}",\n#         "{spec["target"]}",\n'
        f"#         versions=({versions},),\n#     )"
        if framework == "vllm"
        else f'@{hook}("{spec["target"]}", versions=({versions},))'
    )
    api_py = f'''{_LICENSE}
from __future__ import annotations

from aklr.core.runtime.dispatch import api
from {module}.contract import {constant}

__all__ = ["{contract}"]


@api({constant})
def {contract}({signature}): ...


# The route is not generated yet. It wraps the framework's method that runs the launch once a layer, whole
# (fuse-kernel's whole_layer.md, "On a vLLM runner method"; SGLang's: its section on SGLang):
#
#     {route}
#     def _{method.lstrip("_")}(<the method's own signature>): ...
#
# - Install: AKLR installs a route on a method only where the caller's source calls it by name (`forward(`).
# - Decide alike on every rank: on a key's first eager call (the build key and the rows), every rank's dispatcher
#   verdict agreed over the TP group's CPU group (aklr.plugins.vllm.ranks.agreed), kept for the key's later calls;
#   then every rank serves, or every rank calls the original. A key first met inside a graph capture raises.
# - Serve: the framework's other launches of the layer as it runs them, this op's launch in place of its own,
#   from {out} on. A hand-off the framework's other launch shares with this one (the epoch word) is the kernel's:
#   its runtime module's state(device, tp_size).epoch, from the package the verdict names.
'''
    init_py = f'''{_LICENSE}
from {module}.api import {contract}

__all__ = ["{contract}"]
'''
    return {
        f"{package}/__init__.py": init_py,
        f"{package}/contract.py": contract_py,
        f"{package}/reference.py": reference_py,
        f"{package}/baseline.py": baseline_py,
        f"{package}/api.py": api_py,
    }


def _framework_launch(spec: dict, by_kind: dict) -> tuple[list[str], list[str], list[str]]:
    """The framework's own method that runs the launch (spec["target"]), called on a stand-in of its class (made
    without its __init__: its methods its own) with the launch's tensors and scalars by name: (the lines, the TODOs,
    the imports). Its runtime (the build, scratch, epoch, peers) is the framework object's state, which the spec does
    not give: a TODO, as is each argument's name against the method's own signature."""
    parts = spec["target"].split(".")
    method = len(parts) > 2 and parts[-2][:1].isupper()
    module = ".".join(parts[:-2] if method else parts[:-1])
    head = parts[-2] if method else parts[-1]
    names = [
        p["name"] for p in spec["launch"]["params"] if p["kind"] in ("weight", "input", "scalar", "output")
    ]
    arguments = ", ".join(f"{n}={n}" for n in names)
    outs = [p["name"] for p in by_kind["output"]]
    todos = [
        f"{', '.join(names)}: handed to {parts[-1]} by the launch's names; match them to its own parameters",
    ]
    if method:
        lines = [
            f"runner = {head}.__new__({head})  # {head} without its __init__: its methods, the state set below"
        ]
        todos.append(
            f"runner: {head}'s state the launch reads (its build for the call's build key, its scratch, epoch and "
            "peer memory), set as the framework sets it up"
        )
        lines.append(f"{head}.{parts[-1]}(runner, {arguments})")
    else:
        lines = [f"{head}({arguments})"]
    lines.append("return {" + ", ".join(f'"{o}": {o}' for o in outs) + "}")
    return lines, todos, [f"from {module} import {head}"]


def render_kernel(spec: dict) -> dict[str, str]:
    """kernel.py and runtime.py, the templates the carried build is launched from."""
    by_kind = _params(spec)
    launch = spec["launch"]
    contract = spec["contract"]
    ranks = spec.get("ranks")
    key = list((spec.get("build_key") or {}).keys())
    params = api_params(spec)
    var = next((n for n, a in spec["axes"].items() if a.get("var")), None)
    rows_from = next(
        (
            p["name"]
            for p in by_kind["input"] + by_kind["weight"]
            if p["shape"] and p["shape"][0] == var and not p.get("optional")
        ),
        (by_kind["input"] or by_kind["weight"] or by_kind["output"])[0]["name"],
    )
    build = launch.get("build", "")
    local = ["from . import runtime"]
    if build:
        mod, _, fn = build.rpartition(".")
        local.append(f"from .{mod} import {fn}")
    else:
        fn = "build"
    caller = "launcher"
    if launch.get("with"):
        wmod, _, wfn = launch["with"].rpartition(".")
        local.append(f"from .{wmod} import {wfn}")
    args = []
    for p in launch["params"]:
        if "arg" in p:
            args.append(p["arg"])
        elif p["kind"] == "runtime":
            args.append(_RUNTIME_ARGS[p["runtime"]])
        else:
            args.append(p["name"])
    imports = "import functools\n" + ("\nimport torch\n" if any("torch." in a for a in args) else "")
    keyed = ", ".join(key)
    tp = ranks or "1"
    call = (
        f"{launch['with'].rpartition('.')[2]}({caller}, {', '.join(args)})"
        if launch.get("with")
        else f"{caller}({', '.join(args)})"
    )
    call_text = textwrap.fill(
        call, 106, subsequent_indent=" " * 8, break_long_words=False, break_on_hyphens=False
    )
    title = spec["description"].split(". ", 1)[0].rstrip(".")
    head = _doc(f"{title}, in one launch a rank ({contract}).")
    kernel_py = f'''"""{head}

TODO: how the launch computes, stage by stage (what each workgroup does, what it hands on, what crosses the
ranks): AKLR's audit rejects an entry file without a docstring, and this docstring is the kernel's description.
"""

{imports}
{chr(10).join(local)}


@functools.cache
def _launcher({keyed + ", " if keyed else ""}rows):
    """The launch built for one build key at ``rows`` rows, kept: a compile function (AKLR's kernel rules), so
    the build and its compilation happen at a Point's first call, never inside a captured one."""
    # TODO: the build's own key from these values (its key type, the build's other fields)
    return {fn}({", ".join(f"{k}={k}" for k in key) + ", " if key else ""}rows=rows)


def run(*, {", ".join(n for n, _ in params)}):
    """{contract}'s launch on the call's tensors, its outputs written in place; the scratch, the epoch and the
    peer memory are this rank's runtime's (runtime.py)."""
    rows = {rows_from}.shape[0]
    device = {rows_from}.device
    state = runtime.state(device, {tp})
    scratch = runtime.scratch(device, rows{", " + keyed if keyed else ""})
    launcher = _launcher({keyed + ", " if keyed else ""}rows)
    {call_text}
'''
    runtime_py = f'''"""What {contract}'s launches keep per rank between calls, built once in functools.cache'd functions (AKLR's
kernel rules allow a compile function's allocations):

- the scratch: one buffer a build key and row count, zeroed once at its allocation and never between launches.
  The launch's mailboxes carry the epoch in their tags, so a word an earlier launch left passes no wait; a word
  the allocator left (another kernel's data) could equal the first launches' tags, hence the zeros.
- the epoch: word 0 of ``state(...).epoch``, which the launch moves on itself, once a launch, on the device (every
  workgroup's first thread counts itself in when it is through, the last one stores the next epoch; every access
  of the word device-scope). The host only zeroes it, once: a CUDA graph's replay is a new launch. A launch of
  another op the hand-offs are shared with reads the same word, from this module.
- the peers: an uncached buffer on every rank, and each rank's address of every rank's buffer, mapped through
  HIP's IPC handles traded over torch.distributed's default group (all_gather_object: whatever its backend, no
  CPU all-reduce).

TODO: the sizes (EPOCH_WORDS, PEER_BYTES, scratch_bytes) from the carried build's own layout.
"""

import ctypes
import functools
import os
from typing import NamedTuple

import torch
import torch.distributed as dist

# TODO: the words of the epoch buffer the launch reads (the epoch first, then its own counters and marks)
EPOCH_WORDS = 1
# TODO: the bytes of a rank's peer buffer (0: the launch sums over no group)
PEER_BYTES = 0
# a peer maps an IPC handle in 2 MiB granules: a partial last granule faults there
_GRANULE = 2 << 20
_HANDLE_BYTES = 64
_UNCACHED = 0x3  # hipExtMallocWithFlags: hipDeviceMallocUncached
_LAZY_PEER_ACCESS = 0x1  # hipIpcOpenMemHandle: hipIpcMemLazyEnablePeerAccess


class _Handle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * _HANDLE_BYTES)]


class Peers(NamedTuple):
    """This rank's buffer (a view of memory never freed), its device address, and every rank's address of its
    own buffer in rank order (int64, on the device)."""

    bytes: torch.Tensor
    local: int
    addresses: torch.Tensor


class State(NamedTuple):
    epoch: torch.Tensor
    peers: Peers | None
    rank: int


class _DeviceBytes:
    """``nbytes`` at a device address, as torch takes a foreign buffer."""

    def __init__(self, address, nbytes):
        self.__cuda_array_interface__ = {{"shape": (nbytes,), "typestr": "|u1", "data": (address, False), "version": 3}}


@functools.cache
def _hip():
    """The HIP runtime torch has loaded, not a second copy."""
    for name in ("libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"):
        try:
            lib = ctypes.CDLL(name, mode=os.RTLD_NOLOAD)
            break
        except OSError:
            continue
    else:
        raise RuntimeError("torch has loaded no HIP runtime (libamdhip64)")
    void_p = ctypes.c_void_p
    for fn, args in (
        ("hipExtMallocWithFlags", [ctypes.POINTER(void_p), ctypes.c_size_t, ctypes.c_uint]),
        ("hipMemset", [void_p, ctypes.c_int, ctypes.c_size_t]),
        ("hipDeviceSynchronize", []),
        ("hipIpcGetMemHandle", [ctypes.POINTER(_Handle), void_p]),
        ("hipIpcOpenMemHandle", [ctypes.POINTER(void_p), _Handle, ctypes.c_uint]),
    ):
        getattr(lib, fn).argtypes = args
        getattr(lib, fn).restype = ctypes.c_int
    lib.hipGetErrorString.argtypes = [ctypes.c_int]
    lib.hipGetErrorString.restype = ctypes.c_char_p
    return lib


def _check(err, what):
    if err:
        raise RuntimeError(f"{{what}}: {{_hip().hipGetErrorString(err).decode(errors='replace')}}")


def _alloc_uncached(nbytes):
    """``nbytes`` (whole granules) of zeroed device memory past every cache, on the current device; the zeros
    land before a peer maps it."""
    hip, address = _hip(), ctypes.c_void_p()
    _check(hip.hipExtMallocWithFlags(ctypes.byref(address), nbytes, _UNCACHED), "hipExtMallocWithFlags")
    _check(hip.hipMemset(address, 0, nbytes), "hipMemset")
    _check(hip.hipDeviceSynchronize(), "hipDeviceSynchronize")
    return int(address.value)


def peer_buffer(nbytes, npes, device):
    """A zeroed uncached buffer of ``nbytes`` on this rank and, with ``npes`` > 1, every rank's address of its
    own, each rank mapping the others' through their IPC handles, traded over the default group of ``npes``
    ranks. Collective: every rank calls it at the same point (``state``, a compile function, alone calls it).
    Never freed: pages used uncached, then reused by ordinary allocations, gave later kernels stale lines."""
    hip = _hip()
    local = _alloc_uncached(-(-nbytes // _GRANULE) * _GRANULE)
    view = torch.as_tensor(_DeviceBytes(local, nbytes), device=device)
    addresses = [local]
    if npes > 1:
        handle = _Handle()
        _check(hip.hipIpcGetMemHandle(ctypes.byref(handle), ctypes.c_void_p(local)), "hipIpcGetMemHandle")
        offers = [None] * npes
        dist.all_gather_object(offers, (nbytes, bytes(handle)))
        if any(offered != nbytes for offered, _ in offers):
            raise RuntimeError(
                f"the ranks offer {{[offered for offered, _ in offers]}} bytes: they set up in different orders"
            )
        addresses = []
        for peer, (_, raw) in enumerate(offers):
            if peer == dist.get_rank():
                addresses.append(local)
                continue
            mapped = ctypes.c_void_p()
            _check(
                hip.hipIpcOpenMemHandle(ctypes.byref(mapped), _Handle.from_buffer_copy(raw), _LAZY_PEER_ACCESS),
                "hipIpcOpenMemHandle",
            )
            addresses.append(int(mapped.value))
    return Peers(view, local, torch.tensor(addresses, dtype=torch.int64, device=device))


@functools.cache
def state(device, tp_size):
    """This rank's epoch words and peer buffer, which every launch on ``device`` shares. Collective with
    ``tp_size`` > 1: torch.distributed's default group is the TP group, every rank calls it at its first launch."""
    rank = 0
    if tp_size > 1:
        if dist.get_world_size() != tp_size:
            raise ValueError(f"the default group has {{dist.get_world_size()}} ranks, the call's tp_size is {{tp_size}}")
        rank = dist.get_rank()
    # the HIP runtime allocates on the current device, which a caller need not have set
    with torch.cuda.device(device):
        epoch = torch.zeros(EPOCH_WORDS, dtype=torch.int32, device=device)
        peers = peer_buffer(PEER_BYTES, tp_size, device) if PEER_BYTES else None
    return State(epoch, peers, rank)


def scratch_bytes(rows, *key):
    """TODO: the bytes the launch's scratch layout takes at ``rows`` rows for the build key ``key`` (the carried
    build's own layout function)."""
    raise NotImplementedError("the scratch layout's size, from the carried build")


@functools.cache
def scratch(device, rows, *key):
    """The scratch of the launches of one build key at ``rows`` rows: one buffer, zeroed here and never again (the
    module's docstring), allocated at a Point's first call."""
    return torch.zeros(scratch_bytes(rows, *key), dtype=torch.uint8, device=device)
'''
    return {"kernel.py": kernel_py, "runtime.py": runtime_py}


def points(spec: dict) -> list[dict]:
    """The spec's points with every tensor's dtype at each (None for an optional input the point leaves out) and
    their layout variants."""
    by_kind = _params(spec)
    found = []
    for point in spec.get("points") or []:
        attrs = dict(point.get("attrs") or {})
        dtypes = {}
        for p in by_kind["weight"] + by_kind["input"] + by_kind["output"]:
            present = not p.get("optional") or attrs.get(f"has_{p['name']}", False)
            if p.get("optional"):
                attrs.setdefault(f"has_{p['name']}", False)
            dtypes[p["name"]] = p["dtype"] if present else None
        found.append(
            {
                "axes": point["axes"],
                "attrs": attrs,
                "dtypes": dtypes,
                "layout_variant": point.get("layout_variant", "row_major"),
            }
        )
    return found


def write(spec_path: Path, aklr_root: Path, kernel_dir: Path | None, force: bool = False) -> list[Path]:
    spec = json.loads(spec_path.read_text())
    files = {aklr_root / rel: text for rel, text in render(spec).items()}
    if kernel_dir is not None:
        files.update({kernel_dir / name: text for name, text in render_kernel(spec).items()})
    existing = [str(p) for p in files if p.exists()]
    if existing and not force:
        raise SpecError(f"already there (use --force): {', '.join(existing)}")
    plugin = aklr_root / "aklr" / "plugins" / spec["framework"]
    paths = list(files)
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        for parent in path.parents:  # a directory the plugin did not have yet is a package too
            if parent == plugin or plugin not in parent.parents:
                break
            if not (parent / "__init__.py").exists():
                (parent / "__init__.py").write_text("")
                paths.append(parent / "__init__.py")
    if shutil.which("ruff"):
        subprocess.run(["ruff", "format", "-q", *map(str, paths)], cwd=aklr_root, check=False)
    return paths


def checklist(spec: dict, kernel_dir: Path | None, schemas: list[Path]) -> str:
    framework, contract = spec["framework"], spec["contract"]
    package = f"aklr/plugins/{framework}/{spec['package']}"
    steps = [
        f"reference.py (under {package}): the composition of the existing ops' references, sums in rank order; "
        "on the CPU, one rank against the composition bit for bit, and a term dropped at a time against the bound "
        "(whole_layer.md, steps 6 and the bound's check)",
        f"baseline.py: {framework}'s own method that runs the launch, on a stand-in of its class: its TODOs (the "
        "runner's state, the arguments' names against the method's signature; setup: the framework's groups over the "
        "default group). It is the framework's own code (framework_call): opcheck and the forge driver check a "
        "candidate against it by the contract's bounds",
        f"kernel.py and runtime.py{f' in {kernel_dir}' if kernel_dir else ''}: the build's key, the scratch size, "
        "the epoch words, the peer bytes (the TODOs); the carried sources beside them (fuse_kernel carry --package)",
        f"a small OpCase for {contract}@1.0 in tests/plugins/{framework}/cases.py (the registration test fails "
        "without one), then pytest tests/plugins/aiter/provider/test_contracts.py",
        "fuse_kernel carry --audit <the kernel directory> --contract "
        f"{contract}@1.0, then a schema a scenario and python -m aklr validate --validators audit <its files>",
        "on the GPUs, in the framework's image: accuracy, then timing against the baseline (about 1.00x), then "
        "the route (api.py's TODO) and the served arms",
    ]
    if schemas:
        steps.insert(4, "the schemas written: " + " ".join(str(s) for s in schemas))
    return "Next, in this order:\n" + "\n".join(f" {i}. {s}" for i, s in enumerate(steps, 1)) + "\n"

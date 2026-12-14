"""The files of a new op that replaces one framework function, from a spec.

An op that fuses kernels across a framework function is a package under `aklr/plugins/<framework>/`: a contract,
a reference, a baseline, an api function and a route. Most of it is fixed by the spec's tensors and by the
function's signature; `render` writes that part and leaves stubs, each saying what goes there, for what only the
author knows: the reference's arithmetic, the baseline's call of the framework's own code, and the predicate that
says which calls the op does not take. Until the predicate is written the route falls back on every call.

The spec is JSON:

    {"framework": "sglang",                                   # or "vllm"
     "target": "sglang.srt.layers.quantization.fp8_utils.aiter_w8a8_block_fp8_linear",
     "caller": "...",                                         # vllm only: the function that looks the target up
     "defined_in": "...",                                     # only when "target" is a name its module imports:
                                                              # the function's definition, for the signature
     "versions": ["0.5.23"],
     "package": "layers/fp8_utils",                           # under aklr/plugins/<framework>/; its last part is op_type
     "contract": "block_fp8_linear",                          # the id is <contract>@1.0, the api function <contract>
     "description": "x @ weight.T for BF16 x and ...",
     "axes": {"n_tokens": {"doc": "Rows of x.", "lo": 1, "hi": 1048576, "var": true},
              "n": {"doc": "Output columns.", "lo": 16, "hi": 262144, "multiple_of": 16},
              "scale_rows": {"doc": "Weight-scale rows.", "derived": "ceil_div(n, 128)"}},
     "inputs": {"x": {"doc": "Activations.", "shape": ["n_tokens", "k"], "dtype": "bfloat16"},
                "weight": {"doc": "...", "shape": ["n", "k"], "dtype": "float8_e4m3fn", "lifetime": "weight"},
                "weight_scale": {"doc": "...", "shape": ["scale_rows", "scale_columns"], "dtype": "float32",
                                 "lifetime": "weight", "log_uniform": [-3, 0]}},
     "outputs": {"out": {"doc": "...", "shape": ["n_tokens", "n"], "dtype": "bfloat16", "bound": "GEMM_BF16_SNR"}},
     "variants": {"weight_shuffled": {"layouts": {"weight": "Preshuffle(tile=(16, 16))"},
                                      "detect": {"weight.is_shuffled": true}}},   # optional; row_major is always first
     "call": {"x": "input.view(-1, input.shape[-1])", "weight": "weight", "weight_scale": "weight_scale"},
     "returns": "out.view(*input.shape[:-1], weight.shape[0])"}                   # the route's value, from `out`

`call` maps each op input to an expression over the target's parameters; `returns` turns the op's first output
into what the target returns. An input with an `index` (scaffold --from-trace marks the integer tensors that address
others: offsets, slot ids, a value a row) gets a TODO in place of its distribution, with AKLR's that may fit. Scalars, attrs and optional tensors are not generated: add them to contract.py by
hand (an integer scalar needs `default=`).

A stretch over several functions of one caller, and a target that writes its result into a parameter, take more
fields (`scaffold --from-trace` fills all of them, fuse_kernel/from_trace.py):

     "callees": ["<caller module>.quantize", "<caller module>._launch"],   # what the caller looks up, in its order;
                                                                            # the last is "target"
     "prologue": {"callee": "<caller module>.quantize",    # a call before the target whose results the target
                  "defined_in": "...",                     # takes (a quantizer, a norm): its route hands its input
                  "passes": "x",                           # `passes` on as it is and a marker in place of its other
                  "into": ["x", "x_scale"]},               # results; `into` are the target's parameters that get
                                                           # them. The target's route runs the op on the input when
                                                           # it sees the marker, and where the op declines, the
                                                           # prologue's own function and then its own
                                                           # A prologue that writes its result into a parameter
                                                           # the target reads (a scorer into `score`) takes
                                                           # "writes": {"score": "score"} (its parameter -> the
                                                           # target's) in place of passes / into: its route defers
                                                           # the call and writes nothing, and "call" reads the
                                                           # deferred call's arguments as `call["<name>"]`
     "out": {"out": "out"},                                # an output -> the target's parameter it writes into;
     "returns": "None",                                    # then the route's value once served
     "baseline": {"module": "<caller module>", "imports": [...], "statements": [...],   # the caller's own code
                  "unless": "...", "allocate": {"out": "torch.empty(...)"}, "calls": [...]},  # for the stretch
     "stored_as": {"weight_scale": "uint8"},               # an input the framework holds in another storage dtype
     "points": [{"axes": {"n": 1792, "k": 5120}, "labels": [...]}], "rows": [96, 288],  # a schema a point, a
     "row_axis": "n_tokens", "language": "triton", "kernel_dir": "<dir with kernel.py>",  # workload a row count
     "requires": {"flydsl": ">=0.4.2", "aiter": ">=0.1.21"}}   # optional: else the plugin's schemas' usual

With "prologue" or "out" the two routes are one group, and their predicates are derived: a parameter the op does
not take must be at its default (the prologue's replay calls it with `passes` alone). With "baseline" the baseline
replays the caller's statements on the branch serving takes. With "points" and "kernel_dir" the schemas are
written too (AKLR's own code makes them, in a subprocess from the checkout).
"""

from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path

_LICENSE = "# SPDX-License-Identifier: MIT\n# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.\n"
_SEMANTICS = {"FiniteDistribution", "LogUniformDistribution", "DType"}
_DTYPE_NAME = re.compile(r"^(bfloat16|float(16|32|64)|float8_\w+|u?int(8|16|32|64)|bool)$")
_EXACT = {
    "uint8",
    "int8",
    "int32",
    "int64",
    "bool",
}  # dtypes AKLR's tolerance() has none for: compared exactly
_MX_HEAD = """
# an MX pair's values, decoded with their scales, against the reference's unquantized rows (reference.py's check):
# a correct kernel's error is its own MX rounding (about 30 dB for e4m3 values); the author's to set from the format
MX_VALUES_SNR = SqnrBound(min_sqnr_db=25.0)
"""


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    module: str  # the dotted module that defines it
    qualname: str  # function, or Class.method
    parameters: str  # its parameter list as source, annotations dropped
    reads: tuple = ()  # a method's: the attributes of its first parameter (self) its body reads


def _self_reads(function: ast.AST, name: str) -> tuple:
    """The attributes of `name` (a method's self) `function` reads, sorted; those it calls (its methods, which a
    stand-in of its class has) left out."""
    called = {
        id(n.func)
        for n in ast.walk(function)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    }
    return tuple(
        sorted(
            {
                n.attr
                for n in ast.walk(function)
                if isinstance(n, ast.Attribute)
                and isinstance(n.value, ast.Name)
                and n.value.id == name
                and id(n) not in called
            }
        )
    )


def target_of(source_root: Path, dotted: str) -> Target:
    """The function `dotted` names, read from the framework's source tree (nothing is imported). `source_root`
    is the directory that holds the top package; the package's own directory is taken for its parent."""
    parts = dotted.split(".")
    if not (source_root / parts[0]).exists() and source_root.name == parts[0]:
        source_root = source_root.parent
    for cut in range(len(parts) - 1, 0, -1):
        base = source_root.joinpath(*parts[:cut])
        file = base.with_suffix(".py") if base.with_suffix(".py").is_file() else base / "__init__.py"
        if file.is_file():
            node: ast.AST = ast.parse(file.read_text())
            for name in parts[cut:]:
                found = [
                    n
                    for n in getattr(node, "body", [])
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == name
                ]
                if not found:
                    imported = any(
                        isinstance(n, (ast.Import, ast.ImportFrom))
                        and any((a.asname or a.name) == name for a in n.names)
                        for n in ast.walk(node)
                    )
                    raise SpecError(
                        f"{dotted}: {file} imports {name!r}, it does not define it. Keep this name as the spec's "
                        '"target" (a route replaces the binding the caller looks up) and name the function\'s '
                        'definition in "defined_in"'
                        if imported
                        else f"{dotted}: no {name!r} in {file}"
                    )
                node = found[-1]
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                raise SpecError(f"{dotted} is not a function")
            arguments = node.args
            first = [*arguments.posonlyargs, *arguments.args][:1]
            reads = _self_reads(node, first[0].arg) if len(parts) - cut > 1 and first else ()
            for arg in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if arg is not None:
                    arg.annotation = None
            return Target(".".join(parts[:cut]), ".".join(parts[cut:]), ast.unparse(arguments), reads)
    raise SpecError(f"{dotted}: no module of it under {source_root}")


def resolve(source_root: Path, spec: dict) -> Target:
    """The spec's target. With "defined_in" (the function's definition, when "target" is a name another module
    imports), the signature is the definition's and the route still replaces the binding "target" names: that
    is the one the caller looks up, and a route on the definition would install and never be called."""
    if "defined_in" not in spec:
        return target_of(_root_of(source_root, spec, spec["target"]), spec["target"])
    module, _, name = spec["target"].rpartition(".")
    defined = spec["defined_in"]
    return Target(module, name, target_of(_root_of(source_root, spec, defined), defined).parameters)


def _root_of(source_root: Path, spec: dict, dotted: str) -> Path:
    """The source tree `dotted` is read from: the framework's, or another package's (spec["source_extra"],
    which `scaffold --from-trace --source-extra` records) where its top package is one."""
    extra = (spec.get("source_extra") or {}).get(dotted.split(".", 1)[0])
    return Path(extra) if extra else source_root


def _q(value) -> str:
    """A string, or a tuple of strings, as source in double quotes."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    items = ", ".join(_q(v) if isinstance(v, (str, tuple, list)) else repr(v) for v in value)
    return f"({items}{',' if len(value) == 1 else ''})"


def _class_name(contract: str, suffix: str) -> str:
    return "".join(word.capitalize() for word in contract.split("_")) + suffix


def _dtype(name: str) -> str:
    return f"DType.{name.upper()}"


def _tensor(name: str, spec: dict, output: bool, imports: set[str], axes: dict | None = None) -> str:
    lines = [
        f'"{name}": TensorSpec(',
        f"    description={_q(spec['doc'])},",
        f"    shape={_q(tuple(spec['shape']))},",
        f"    dtype=DTypeSpec(any_of=({_dtype(spec['dtype'])},)),",
    ]
    if output:
        bound = spec.get("bound", "tolerance")
        if bound == "mx":  # an MX pair's values: decoded with their scales in the reference's check
            imports.add("SqnrBound")
            lines.append("    error_bounds=MX_VALUES_SNR,")
        elif bound == "mx_scales":  # a scale a step off where a group's largest value sits at a power of two
            imports.add("ToleranceBound")
            lines.append("    error_bounds=ToleranceBound(absolute_tolerance=1, relative_tolerance=0),")
        elif bound == "tolerance" and spec["dtype"] in _EXACT:  # integers and bytes: no float tolerance
            imports.add("ToleranceBound")
            lines.append("    error_bounds=ToleranceBound(absolute_tolerance=0, relative_tolerance=0),")
        elif bound == "tolerance":
            imports.add("tolerance")
            lines.append(f"    error_bounds=tolerance({_dtype(spec['dtype'])}),")
        else:
            imports.add(bound)
            lines.append(f"    error_bounds={bound},")
    else:
        if "index" in spec:
            lines += [f"    {line}" for line in _index_note(name, spec["index"], spec["shape"], axes or {})]
            kind = "BYTES" if spec["index"].get("kind") == "bytes" else "INDEX"
            lines.append(f"    distribution=TODO_{kind}_DISTRIBUTION,")
        elif "log_uniform" in spec:
            lo, hi = spec["log_uniform"]
            lines.append(f'    distribution=LogUniformDistribution(log2_lo="{lo}", log2_hi="{hi}"),')
            imports.add("LogUniformDistribution")
        else:
            lines.append("    distribution=FiniteDistribution(),")
            imports.add("FiniteDistribution")
        if "lifetime" in spec:
            lines.append(f"    lifetime={_q(spec['lifetime'])},")
    return "\n".join(lines + ["),"])


def _index_note(
    name: str, index: dict, shape: list[str] | None = None, axes: dict | None = None
) -> list[str]:
    """The comment over an index input's distribution, which the author picks: what the input looks like it holds
    and AKLR's distributions that draw one like it (scaffold --from-trace's `index`)."""
    values = index.get("values")
    seen = (
        f"values in [{values['min']}, {values['max']}]{': -1 pads it' if values['min'] < 0 else ''}"
        if values
        else "values not captured"
        + (": whether -1 pads it is not known" if index.get("kind") == "slots" else "")
    )
    label = "bytes" if index.get("kind") == "bytes" else "index"
    head = textwrap.wrap(
        f"TODO({label}) {name}: {_describe(index, shape or [], axes or {})}"
        + (f"; {seen}" if label == "index" else "")
        + ". Its distribution, one of aklr.core.contract.semantics (fields from the axes):",
        96,
    )
    choices = index.get("choices") or []
    lines = [f"# {line}" for line in head]
    for c in choices:
        if c.get("fits"):
            text = f"{c['use']}: {c['doc']}" + (f"; {c['note']}" if c.get("note") else "")
            lines += [f"#   {line}" for line in textwrap.wrap(text, 96, subsequent_indent="  ")]
    rest = [c["use"].split("(", 1)[0] for c in choices if not c.get("fits")]
    if rest:
        lines += [f"#   {line}" for line in textwrap.wrap("or " + ", ".join(rest), 96)]
    return lines


def _constraints(axes: dict) -> str:
    """The contract's constraints: each var axis that follows the rows equals its expression of them."""
    tied = [f"{n} == {a['equals']}" for n, a in axes.items() if "equals" in a]
    if not tied:
        return ""
    return "    constraints=(\n" + "".join(f"        {_q(t)},\n" for t in tied) + "    ),\n"


def _describe(index: dict, shape: list[str], axes: dict) -> str:
    """An index or byte input's `what`, its shape as the spec has it now (shapes.describe)."""
    sizes = " x ".join(str(axes.get(a, {}).get("equals", axes.get(a, {}).get("derived", a))) for a in shape)
    return index["what"].replace("{sizes}", sizes)


def _axis(name: str, spec: dict) -> str:
    if "derived" in spec:
        return f'"{name}": derived_axis({_q(spec["doc"])}, {_q(spec["derived"])}),'
    extra = (", is_var=True" if spec.get("var") else "") + (", any_size=True" if spec.get("any_size") else "")
    extra += f", multiple_of={spec['multiple_of']}" if "multiple_of" in spec else ""
    return f'"{name}": axis({_q(spec["doc"])}, {spec["lo"]}, {spec["hi"]}{extra}),'


def _variants(spec: dict, imports: set[str]) -> str:
    variants = spec.get("variants") or {}
    if not variants:
        return 'LayoutVariantsSpec(by_name={"row_major": LayoutVariant()})'
    imports.add("LayoutFact")
    facts = sorted({fact for v in variants.values() for fact in v.get("detect", {})})

    def detect(values: dict) -> str:
        items = ", ".join(
            f'LayoutFact(location="tensor_attr", name={_q(fact)}, expected_value={values.get(fact, False)!r})'
            for fact in facts
        )
        return f"({items},)" if facts else "()"

    lines = [f'"row_major": LayoutVariant(detect_facts={detect({})}),']
    for name, variant in variants.items():
        layouts = ", ".join(f'"{tensor}": {layout}' for tensor, layout in variant.get("layouts", {}).items())
        for layout in variant.get("layouts", {}).values():
            imports.add(layout.split("(", 1)[0])
        lines.append(
            f'"{name}": LayoutVariant(layouts={{{layouts}}}, detect_facts={detect(variant.get("detect", {}))}),'
        )
    return (
        "LayoutVariantsSpec(\n    by_name={\n" + textwrap.indent("\n".join(lines), "        ") + "\n    }\n)"
    )


def render(
    spec: dict, target: Target, prologue: Target | None = None, root: str = "", title: str = ""
) -> dict[str, str]:
    """The package's files, by path relative to the checkout; `prologue` is the spec's prologue's function. `root`
    holds the package in place of the framework's plugin (a provider's, provider_op.py), `title` says what the
    contract is in place of the stretch of the target."""
    for key in (
        "framework",
        "target",
        "versions",
        "package",
        "contract",
        "description",
        "axes",
        "inputs",
        "outputs",
        "call",
        "returns",
    ):
        if key not in spec:
            raise SpecError(f"the spec has no {key!r}")
    framework, contract = spec["framework"], spec["contract"]
    if framework not in ("sglang", "vllm"):
        raise SpecError(f"framework {framework!r} is not sglang or vllm")
    if framework == "vllm" and "caller" not in spec:
        raise SpecError("a vllm spec names the caller that looks the target up")
    if set(spec["call"]) != set(spec["inputs"]):
        raise SpecError(f"call maps {sorted(spec['call'])}, the op's inputs are {sorted(spec['inputs'])}")
    package = f"{root or f'aklr/plugins/{framework}'}/{spec['package']}"
    module = package.replace("/", ".")
    op_type = spec["package"].rsplit("/", 1)[-1]
    constant, reference, baseline = (
        contract.upper(),
        _class_name(contract, "Reference"),
        _class_name(contract, "Baseline"),
    )
    inputs, outputs = list(spec["inputs"]), list(spec["outputs"])
    out = outputs[0]

    imports: set[str] = {"DType"}
    tensors = "\n".join(_tensor(n, s, False, imports, spec["axes"]) for n, s in spec["inputs"].items())
    produced = "\n".join(_tensor(n, s, True, imports) for n, s in spec["outputs"].items())
    variants = _variants(spec, imports)
    spec_names = ["DTypeSpec", "LayoutVariant", "LayoutVariantsSpec", "TensorSpec", "axis"]
    if any("derived" in a for a in spec["axes"].values()):
        spec_names.append("derived_axis")
    if "LayoutFact" in imports:
        spec_names.append("LayoutFact")
        imports.discard("LayoutFact")
    semantics = ",\n    ".join(sorted(imports, key=lambda n: (not n.isupper(), n)))
    spec_imports = ",\n    ".join(sorted(spec_names))
    first = re.split(r":|[.](?=\s|$)", spec["description"])[
        0
    ]  # the first clause; a decimal point is not its end
    heading = textwrap.fill(
        (title or f"{first}: the stretch of {target.qualname} that AKLR runs as one op") + ".", 110
    )
    contract_py = f'''{_LICENSE}
"""{heading}"""

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    {semantics},
)
from aklr.core.contract.spec import (
    {spec_imports},
)
from {module}.baseline import {baseline}
from {module}.reference import {reference}

__all__ = ["CONTRACTS", "{constant}"]
{_MX_HEAD if spec.get("mx") else ""}
{constant} = OpContract(
    contract_id="{contract}@1.0",
    description={_q(spec["description"])},
    op_type="{op_type}",
    axes={{
{textwrap.indent(chr(10).join(_axis(n, a) for n, a in spec["axes"].items()), "        ")}
    }},
{_constraints(spec["axes"])}    inputs={{
{textwrap.indent(tensors, "        ")}
    }},
    outputs={{
{textwrap.indent(produced, "        ")}
    }},
    layout_variants={textwrap.indent(variants, "    ").lstrip()},
    reference={reference}(),
    baseline={baseline}(),
)

CONTRACTS = ({constant},)
'''
    arguments = ", ".join(inputs)
    reference_py = f'''{_LICENSE}
"""{contract} from its arithmetic."""

from aklr.core.contract.reference import OpReference

__all__ = ["{reference}"]


class {reference}(OpReference):
    def reference(self, *, {arguments}, **_):
        """The right answer, from the math: float32 throughout, rounding only where every correct kernel rounds
        (a quantization that is part of the op), independent of any kernel and of the baseline. Returns each
        output in the dtype the contract declares and never writes the call's tensors."""
        raise NotImplementedError("write {contract}'s arithmetic")  # return {{"{out}": ...}}
'''
    if spec.get("mx"):
        reference_py = _reference_mx(spec, reference, arguments)
    outputs_none = ", ".join(f"{name}=None" for name in outputs)
    baseline_py = _baseline_call(spec, target, baseline)
    name = "_" + target.qualname.rsplit(".", 1)[-1].lstrip("_")
    parameters = [a.arg for a in ast.parse(f"def f({target.parameters}): pass").body[0].args.args]  # type: ignore[attr-defined]
    call = ", ".join(f"{op_input}={expression}" for op_input, expression in spec["call"].items())
    versions = ", ".join(f'"{v}"' for v in spec["versions"])
    if framework == "sglang":
        decorator = f'@sglang_route(f"{{_MODULE}}.{target.qualname}", versions=({versions},))'
        hook = "from aklr.plugins.sglang.hook import sglang_route"
    else:
        decorator = f'@vllm_route(\n    "{spec["caller"]}",\n    f"{{_MODULE}}.{target.qualname}",\n    versions=({versions},),\n)'
        hook = "from aklr.plugins.vllm.hook import vllm_route"
    serve = (
        f"    return {contract}({call})"  # a FallbackReason passes through as it is
        if spec["returns"].strip() == out
        else f"    {out} = {contract}({call})\n    if isinstance({out}, FallbackReason):\n        return {out}\n"
        f"    return {spec['returns']}"
    )
    api_py = f'''{_LICENSE}
from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
{hook}
from {module}.contract import {constant}

__all__ = ["{contract}"]

_MODULE = "{target.module}"


@api({constant})
def {contract}({arguments}, {outputs_none}): ...


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
{decorator}
def {name}({target.parameters}):
    """The stretch of {target.qualname} the op covers, as one op call; every other branch stays {framework}'s."""
    if _falls_back({", ".join(parameters)}):
        return FallbackReason.OUT_OF_CONTRACT
{serve}


def _falls_back({", ".join(parameters)}) -> bool:
    """Whether the call takes a branch of {target.qualname} the op does not cover. List every other branch of the
    function, for each framework version the route names: an argument the op has no input for, a dtype or layout
    it does not take, a mode (a graph kind, a parallelism setting) the baseline does not replay, no rows.
    Shapes, dtypes and row counts the contract already states are left to the op."""
    return True  # falls back on every call until the branches are listed
'''
    if "prologue" in spec or "out" in spec:
        if "prologue" in spec and prologue is None:
            raise SpecError("a spec with a prologue needs the prologue's function to render")
        api_py = _api_stretch(spec, target, prologue, module, constant)
    if "baseline" in spec:
        baseline_py = _baseline_stretch(spec, target, baseline)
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


def _reference_mx(spec: dict, cls: str, arguments: str) -> str:
    """reference.py for an op with MX output pairs: the stub, and the check that decodes each pair together."""
    contract = spec["contract"]
    pairs = [(m["values"], m["scales"], m["group"]) for m in spec["mx"]]
    returns = ", ".join(f'"{v}_rows": ..., "{s}": ...' for v, s, _ in pairs)
    return f'''{_LICENSE}
"""{contract} from its arithmetic."""

from aklr.core.contract.reference import OpReference

__all__ = ["{cls}"]

# each MX output pair: its values, its scales, the values a scale
_MX = {tuple(pairs)!r}


class {cls}(OpReference):
    def reference(self, *, {arguments}, **_):
        """The right answer, from the math: float32 throughout, rounding only where every correct kernel rounds,
        independent of any kernel and of the baseline; never writes the call's tensors. For each MX output pair it
        returns the unquantized float32 rows under "<values>_rows" and its own scales of them, which check reads."""
        raise NotImplementedError("write {contract}'s arithmetic")  # return {{{returns}}}

    def check(self, outputs, expected, schema):
        """Each MX pair decoded together, its values times two to its scale less 127, a scale a group, against the
        reference's unquantized rows under the values' bound: a store rounds every value, and may move a scale a
        step where a group's largest value sits at a power of two, so neither is compared alone. The scales under
        their own bound, every other tensor as OpReference compares it."""
        from aklr.core.contract.semantics import to_float32

        bounds = {{n: s.error_bounds[0][1] for n, s in schema.tensors().items() if s.error_bounds}}
        failures = {{}}
        for values, scales, group in _MX:
            decoded = outputs[values].float()
            exponents = to_float32(outputs[scales].contiguous(), "float8_e8m0")
            decoded = (decoded.unflatten(-1, (-1, group)) * exponents.unsqueeze(-1)).flatten(-2)
            is_passed, why = bounds[values].compare(decoded, expected[f"{{values}}_rows"])
            if not is_passed:
                failures[values] = f"decoded with its scales: {{why}}"
            is_passed, why = bounds[scales].compare(outputs[scales].int(), expected[scales].int())
            if not is_passed:
                failures[scales] = why
        paired = {{n for values, scales, _ in _MX for n in (values, scales)}}
        for name, bound in bounds.items():
            if name not in paired:
                is_passed, why = bound.compare(outputs[name], expected[name])
                if not is_passed:
                    failures[name] = why
        return failures
'''


def _pinned_test(name: str, value) -> str:
    """The test a call fails when `name` is not the value the op assumes."""
    return f"{name} is not {value!r}" if value is None or isinstance(value, bool) else f"{name} != {value!r}"


def _default_checks(
    parameters: str, taken: set[str], pinned: dict | None = None
) -> tuple[list[str], list[str]]:
    """For a signature: a test a parameter the op does not take fails (it is not at the value every call passes,
    `pinned`, which the op assumes; else at its default), and the parameters with no default the op ignores."""
    function = ast.parse(f"def f({parameters}): pass").body[0]
    args = function.args  # type: ignore[attr-defined]
    positional = [*args.posonlyargs, *args.args]
    defaults = {a.arg: d for a, d in zip(positional[len(positional) - len(args.defaults) :], args.defaults)}
    defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
    tests, ignored = [], []
    for a in [*positional, *args.kwonlyargs]:
        if a.arg in taken:
            continue
        if a.arg in (pinned or {}):
            tests.append(_pinned_test(a.arg, pinned[a.arg]))  # type: ignore[index]
            continue
        if a.arg not in defaults:
            ignored.append(a.arg)
            continue
        value = defaults[a.arg]
        constant = isinstance(value, ast.Constant) and (value.value is None or isinstance(value.value, bool))
        same = "is not" if constant else "!="
        tests.append(f"{a.arg} {same} {ast.unparse(value)}")
    return tests, ignored


def _none_checks(parameters: str, inputs: set[str]) -> list[str]:
    """A test each parameter the op takes as an input, None by default, is None: a call without it (a global scale
    left out) stays the framework's, as the op needs the tensor."""
    function = ast.parse(f"def f({parameters}): pass").body[0]
    args = function.args  # type: ignore[attr-defined]
    positional = [*args.posonlyargs, *args.args]
    defaults = {a.arg: d for a, d in zip(positional[len(positional) - len(args.defaults) :], args.defaults)}
    defaults.update({a.arg: d for a, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
    return [
        f"{a} is None"
        for a, d in defaults.items()
        if a in inputs and isinstance(d, ast.Constant) and d.value is None
    ]


def _names_in(expressions: list[str]) -> set[str]:
    """The names expressions over a target's parameters read (`out[0]` reads `out`)."""
    return {n.id for e in expressions for n in ast.walk(ast.parse(e, mode="eval")) if isinstance(n, ast.Name)}


def _parameter_names(parameters: str) -> list[str]:
    args = ast.parse(f"def f({parameters}): pass").body[0].args  # type: ignore[attr-defined]
    return [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]


def _forwarded(parameters: str) -> str:
    """The call that hands a route's parameters on to the original, each by the kind it was declared with."""
    args = ast.parse(f"def f({parameters}): pass").body[0].args  # type: ignore[attr-defined]
    parts = [a.arg for a in (*args.posonlyargs, *args.args)]
    if args.vararg:
        parts.append(f"*{args.vararg.arg}")
    parts += [f"{a.arg}={a.arg}" for a in args.kwonlyargs]
    if args.kwarg:
        parts.append(f"**{args.kwarg.arg}")
    return ", ".join(parts)


def _deferred_routes(
    spec: dict, target: Target, prologue: Target, decorator, op_call: str, returns: str
) -> str:
    """The two routes of a prologue that writes its result into a parameter the target reads: the prologue's route
    keeps its call and writes nothing; the target's, handed the buffer that call named, runs the op on the call's
    arguments, and where the op declines, the prologue's own function on them and then its own."""
    framework, contract = spec["framework"], spec["contract"]
    p = spec["prologue"]
    ((written, read),) = p["writes"].items()
    prologue_name = "_" + prologue.qualname.rsplit(".", 1)[-1].lstrip("_")
    main_name = "_" + target.qualname.rsplit(".", 1)[-1].lstrip("_")
    names = _parameter_names(prologue.parameters)
    taken = set(re.findall(r'call\["(\w+)"\]', " ".join(spec["call"].values()))) | {written}
    tests, _ = _default_checks(prologue.parameters, taken, spec.get("pinned"))
    refuse = " or ".join(tests) or "False"
    target_tests, ignored = _default_checks(
        target.parameters,
        _names_in([v for v in spec["call"].values() if "call[" not in v])
        | _names_in(list((spec.get("out") or {}).values()))
        | {read},
        spec.get("pinned"),
    )
    target_refuse = " or ".join(["call is None", f'call["{written}"] is not {read}', *target_tests])
    kept = ", ".join(f'"{n}": {n}' for n in names)
    prologue_short = prologue.qualname.rsplit(".", 1)[-1]
    target_short = target.qualname.rsplit(".", 1)[-1]
    outs = ", ".join((spec.get("out") or {}).values()) or "its outputs"
    q = '"' * 3
    return f"""

# The call {prologue_name}'s route deferred, until {main_name}'s takes it: the caller makes the two back to back,
# {written} between them its own.
_deferred: dict | None = None


{decorator(p["callee"])}
def {prologue_name}({prologue.parameters}):
    {q}Its call deferred to {contract}, nothing written into {written}; a call with a parameter the op does not take
    away from its default stays {framework}'s.{q}
    global _deferred
    if {refuse}:
        return FallbackReason.OUT_OF_CONTRACT
    _deferred = {{{kept}}}
    return None


{decorator(spec["target"])}
def {main_name}({target.parameters}):
    {q}{contract} into {outs}, on the call {prologue_name}'s route deferred for {read}; where the op
    declines, {framework}'s {prologue_short} on that call and then its own {target_short}. A call on a {read} the
    route did not defer stays {framework}'s. The op ignores {", ".join(ignored) or "no parameter"}.{q}
    global _deferred
    call, _deferred = _deferred, None
    if {target_refuse}:
        return FallbackReason.OUT_OF_CONTRACT
    served = {contract}({op_call})
    if not isinstance(served, FallbackReason):
        return {returns}
    original({prologue_name})(**call)
    return original({main_name})({_forwarded(target.parameters)})
"""


def _api_stretch(spec: dict, target: Target, prologue: Target | None, module: str, constant: str) -> str:
    """api.py for a target that writes into a parameter (`out`), after a prologue whose work the op takes over."""
    framework, contract = spec["framework"], spec["contract"]
    op_type = spec["package"].rsplit("/", 1)[-1]
    inputs, outputs = list(spec["inputs"]), list(spec["outputs"])
    out_map = spec.get("out") or {}
    versions = ", ".join(f'"{v}"' for v in spec["versions"])
    callee_module = spec["target"].rsplit(".", 1)[0]
    if framework == "vllm":
        hook = "from aklr.plugins.vllm.hook import original, vllm_route"

        def decorator(dotted: str) -> str:
            return f'@vllm_route(_CALLER, f"{{_MODULE}}.{dotted.rsplit(".", 1)[-1]}", versions=_VERSIONS, group=_GROUP)'

        head = f'_CALLER = "{spec["caller"]}"\n'
    else:
        hook = "from aklr.plugins.sglang.hook import original, sglang_route"

        def decorator(dotted: str) -> str:
            return f'@sglang_route(f"{{_MODULE}}.{dotted.rsplit(".", 1)[-1]}", versions=_VERSIONS)'

        head = ""
    main_name = "_" + target.qualname.rsplit(".", 1)[-1].lstrip("_")
    op_call = ", ".join(
        [f"{i}={spec['call'][i]}" for i in inputs] + [f"{o}={out_map[o]}" for o in outputs if o in out_map]
    )
    returns = spec.get("returns") or "None"
    pieces = []
    deferred = ""
    if prologue is not None and "writes" in spec["prologue"]:
        pieces.append(_deferred_routes(spec, target, prologue, decorator, op_call, returns))
    elif prologue is not None:
        p = spec["prologue"]
        prologue_name = "_" + prologue.qualname.rsplit(".", 1)[-1].lstrip("_")
        into, passes = p["into"], p["passes"]
        if len(into) < 2:
            raise SpecError(
                "a prologue with one result leaves no place for the marker the target's route reads"
            )
        tests, ignored = _default_checks(prologue.parameters, {passes})
        if ignored:
            raise SpecError(
                f"{p['callee']}: {', '.join(ignored)} have no default: the deferred call cannot be replayed with "
                f"{passes} alone"
            )
        results = ", ".join([passes, *["_DEFERRED"] * (len(into) - 1)])
        prologue_tests = " or ".join(tests) or "False"
        deferred = f'''

class _Deferred:
    """What {prologue_name}'s route returns in place of its other results: its {passes} goes on as it is, for the
    op to take."""

    def __repr__(self) -> str:
        return "<deferred to {contract}>"


_DEFERRED = _Deferred()
'''
        pieces.append(f'''
{decorator(p["callee"])}
def {prologue_name}({prologue.parameters}):
    """{passes} as it is, its work deferred to {contract}; a call with another argument than {passes} stays
    {framework}'s (the deferral replays it with {passes} alone)."""
    if {prologue_tests}:
        return FallbackReason.OUT_OF_CONTRACT
    return {results}
''')
        marker = into[1]
        tests, ignored = _default_checks(
            target.parameters,
            _names_in([*spec["call"].values(), *out_map.values(), *into]),
            spec.get("pinned"),
        )
        served = (
            f"served = {contract}({op_call})\n"
            f"if not isinstance(served, FallbackReason):\n"
            f"    return {returns}"
        )
        take = textwrap.indent(
            f"if not ({' or '.join(tests)}):\n{textwrap.indent(served, '    ')}" if tests else served, "    "
        )
        replay_args = _forwarded(target.parameters)
        pieces.append(f'''
{decorator(spec["target"])}
def {main_name}({target.parameters}):
    """The {into[0]} {prologue_name}'s route deferred, {contract}'s to take into {", ".join(out_map.values()) or "its outputs"}; where
    it declines, {framework}'s {prologue.qualname.rsplit(".", 1)[-1]} and then its own {target.qualname.rsplit(".", 1)[-1]}. A call the
    prologue's route did not defer ({marker} is not the marker) stays {framework}'s. The op ignores
    {", ".join(ignored) or "no parameter"}: it picks its own work split."""
    if {marker} is not _DEFERRED:
        return FallbackReason.OUT_OF_CONTRACT
{take}
    {", ".join(into)} = original({prologue_name})({into[0]})
    return original({main_name})({replay_args})
''')
    else:
        tests, ignored = _default_checks(
            target.parameters, _names_in([*spec["call"].values(), *out_map.values()]), spec.get("pinned")
        )
        tests += _none_checks(target.parameters, _names_in(list(spec["call"].values())))
        refuse = " or ".join(tests) or "False"
        pieces.append(f'''
{decorator(spec["target"])}
def {main_name}({target.parameters}):
    """{contract} into {", ".join(out_map.values()) or "its outputs"}; a call with a parameter the op does not take
    away from its default stays {framework}'s. The op ignores {", ".join(ignored) or "no parameter"}."""
    if {refuse}:
        return FallbackReason.OUT_OF_CONTRACT
    served = {contract}({op_call})
    if isinstance(served, FallbackReason):
        return served
    return {returns}
''')
    callees = " and ".join(c.rsplit(".", 1)[-1] for c in spec.get("callees", [spec["target"]]))
    outputs_none = ", ".join(f"{name}=None" for name in outputs)
    return f'''{_LICENSE}
"""{contract}: {callees} of {framework}'s {spec.get("caller", spec["target"]).rsplit(".", 1)[-1]} as one op.

Generated by fuse_kernel scaffold from {framework}'s source; the routes are one group, so both or neither install.
Each route's condition is derived from its function's signature: a parameter the op does not take must be at its
default."""

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
{hook}
from {module}.contract import {constant}

__all__ = ["{contract}"]

_MODULE = "{callee_module}"
{head}_VERSIONS = ({versions},)
_GROUP = "{op_type}"
{deferred}

@api({constant})
def {contract}({", ".join(inputs)}, {outputs_none}): ...


# Served in CUDA graph capture and eagerly alike: a capture records only a Point an eager call warmed.
{"".join(pieces).lstrip()}'''


FRAMEWORK_CALL = (
    "    # the framework's own code for the stretch, not a reimplementation: opcheck and the forge driver check a\n"
    "    # candidate against it by the contract's bounds (validate checks against the reference alone)\n"
    "    framework_call = True\n"
)


def _unavailable(spec: dict, needs: str) -> str:
    """The start of the message a baseline raises where what it imports (`needs`) cannot be imported."""
    versions = "/".join(spec.get("versions") or []) or "(no version named)"
    return f"baseline unavailable: {needs} not importable here (the route's {spec['framework']} {versions}): "


def _guarded(import_lines: list[str], spec: dict, indent: int = 8) -> str:
    """The framework's imports, an import that fails raising NotImplementedError saying so (validate: the
    baseline declines; the forge driver and opcheck: the baseline is unavailable, a failure they report)."""
    pad = " " * indent
    body = "\n".join(f"{pad}    {line}" for line in import_lines)
    needs = " and ".join(dict.fromkeys(line.split()[1].split(".", 1)[0] for line in import_lines))
    return (
        f"{pad}try:\n{body}\n{pad}except ImportError as e:\n"
        f"{pad}    raise NotImplementedError({_q(_unavailable(spec, needs))} + repr(e)) from e\n"
    )


def _todo_lines(todos: list[str], indent: int = 8) -> str:
    """Each TODO a comment, then a raise naming them: a baseline with a placeholder in it must not run."""
    if not todos:
        return ""
    pad = " " * indent
    lines = [
        textwrap.fill(todo, 110, initial_indent=f"{pad}# TODO(baseline): ", subsequent_indent=f"{pad}#   ")
        for todo in todos
    ]
    short = "; ".join(todo.split(":", 1)[0] for todo in todos)
    lines.append(
        f"{pad}raise NotImplementedError({_q('TODO(baseline): ' + short + ' (see the TODOs above)')})"
    )
    return "\n".join(lines) + "\n"


def _rename(code: str, old: str, new: str) -> str:
    """`code` with the name `old` renamed `new` (a method's self as its stand-in)."""

    class _Renamer(ast.NodeTransformer):
        def visit_Name(self, node):
            if node.id == old:
                return ast.copy_location(ast.Name(new, node.ctx), node)
            return node

    tree = ast.parse(code)
    return ast.unparse(ast.fix_missing_locations(_Renamer().visit(tree)))


def _stand_in(
    cls_module: str, cls: str, reads, given: dict, name: str = "owner"
) -> tuple[list[str], list[str]]:
    """A method's self as a stand-in: the framework's class made without its __init__ (its methods its own), the
    attributes the stretch reads set from `given` (attribute -> an expression of the op's tensors); those it cannot
    set become TODOs."""
    lines = [
        f"# {name}: {cls} made without its __init__, its methods its own and the attributes the stretch reads set",
        "# below; a method called on it reads attributes of its own, and one not set raises AttributeError naming it",
        f"{name} = {cls}.__new__({cls})",
    ]
    lines += [f"{name}.{attr} = {value}" for attr, value in given.items()]
    missing = [attr for attr in reads if attr not in given]
    todos = (
        [
            f"{name}.{', '.join(missing)}: {cls_module}.{cls}'s attributes the stretch reads and the op has no tensor "
            f"for: set them as the framework's {cls} holds them (its constructor's arguments, its weights)"
        ]
        if missing
        else []
    )
    return lines, todos


def _baseline_call(spec: dict, target: Target, cls: str) -> str:
    """baseline.py calling the target itself, the framework's own code, on the op's tensors: each parameter the
    route hands an op input bare gets it back, a parameter with a default keeps it, the outputs the target writes
    are handed in; a method is called on a stand-in of its class. What it cannot derive (an input the route hands on
    reshaped, a parameter the op has no tensor for, a method's attributes) is a TODO in the file, and the method
    raises until they are filled."""
    framework, contract = spec["framework"], spec["contract"]
    inputs, outputs = list(spec["inputs"]), list(spec["outputs"])
    out = outputs[0]
    outputs_none = ", ".join(f"{name}=None" for name in outputs)
    arguments = ast.parse(f"def f({target.parameters}): pass").body[0].args  # type: ignore[attr-defined]
    positional = [*arguments.posonlyargs, *arguments.args]
    params = [a.arg for a in (*positional, *arguments.kwonlyargs)]
    with_default = {a.arg for a in positional[len(positional) - len(arguments.defaults) :]}
    with_default |= {a.arg for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults) if d is not None}
    method = "." in target.qualname
    owner_cls, function = target.qualname.rsplit(".", 1) if method else ("", target.qualname)
    if method:
        params = params[1:]  # self
    given: dict[str, str] = {}
    todos: list[str] = []
    for op_input, expression in spec["call"].items():
        node = ast.parse(expression, mode="eval").body
        root = node
        while isinstance(root, (ast.Call, ast.Attribute, ast.Subscript)):
            root = root.func if isinstance(root, ast.Call) else root.value
        if isinstance(node, ast.Name) and node.id in params:
            given[node.id] = op_input
        elif isinstance(root, ast.Name) and root.id in params:
            given[root.id] = op_input
            todos.append(
                f"{root.id}: the route hands the op {expression}; hand {op_input} back to {function} in the shape "
                f"{framework} passes it"
            )
        else:
            todos.append(
                f"{op_input}: the route takes it as {expression}, which names no parameter of {function}"
            )
    for name, param in (spec.get("out") or {}).items():
        given[param] = name
    keywords = []
    for p in params:
        if p in given:
            keywords.append(f"{p}={given[p]}")
        elif p not in with_default:
            keywords.append(f"{p}=None")
            todos.append(
                f"{p}: {function} takes it and the op has no tensor for it: pass it as {framework} does"
            )
    head = target.qualname.split(".", 1)[0]
    body = []
    if method:
        lines, missing = _stand_in(target.module, owner_cls, target.reads, {})
        body += lines
        todos += missing
        call = f"{owner_cls}.{function}(owner, {', '.join(keywords)})"
    else:
        call = f"{function}({', '.join(keywords)})"
    returns = (spec.get("returns") or "").strip()
    if spec.get("out"):
        body += [f"{call}"]
        body += [f"return {{{', '.join(f'{o!r}: {o}' for o in outputs)}}}".replace("'", '"')]
    elif returns == out:
        body += [f"result = {call}", f'return {{"{out}": result}}']
    elif returns and returns != "None":
        # the route turns the target's value into `out` by an expression of it: the inverse here is the op's shape.
        # The bench reads a baseline's outputs from what it returns (OpBaseline.baseline) and hands it `out` where
        # `out` is a required output: a copy into it there is one the framework never makes, in every ratio to the
        # baseline (an allocated `out` is None in the bench's call, and the copy never ran): the framework's tensor
        # goes back as it is
        body += [
            f"result = {call}",
            f"if {out} is not None:",
            f"    result = result.reshape({out}.shape)",
            f'return {{"{out}": result}}',
        ]
    else:
        body += [f"result = {call}", f'return {{"{out}": result}}']
        todos.append(
            f"{out}: the route returns {returns or 'nothing'}: take {out} from what {function} gives"
        )
    text = "\n".join(f"        {line}" for line in body)
    return f'''{_LICENSE}
"""What {framework} runs for {target.qualname} today: its own function, called on the op's tensors."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["{cls}"]


class {cls}(OpBaseline):
{FRAMEWORK_CALL}
    def baseline(self, *, {", ".join(inputs)}, {outputs_none}):
        """The framework's own code for the stretch {contract} replaces: {target.qualname} with the arguments
        {framework} passes, nothing reimplemented, nothing added. It is timed inside a CUDA graph: capturable."""
{_guarded([f"from {target.module} import {head}"], spec)}{_todo_lines(todos)}{text}
'''


def _baseline_stretch(spec: dict, target: Target, cls: str, heading: str = "", method: str = "") -> str:
    """baseline.py replaying the caller's own statements for the stretch (spec["baseline"]); `heading` and `method`
    say what it runs in place of the framework's stretch (a library's function as a provider op's baseline)."""
    b = spec["baseline"]
    framework = spec["framework"]
    inputs, outputs = list(spec["inputs"]), list(spec["outputs"])
    outputs_none = ", ".join(f"{name}=None" for name in outputs)
    imports = ", ".join(b["imports"])
    # what the caller is handed and writes (its outputs), where validate hands none: from the inputs' shapes
    lines = [
        line for n, e in (b.get("given") or {}).items() for line in (f"if {n} is None:", f"    {n} = {e}")
    ]
    lines += [f"{n} = {n}.view(torch.{d})" for n, d in (spec.get("stored_as") or {}).items()]
    lines += [f"{n} = {n}.view(())" for n in spec.get("held_0d") or []]  # the framework holds it 0-dim
    # a tensor the op takes as [.., rows, k, ..] that the framework holds flat
    lines += [
        f"{n} = {n}.view(-1)" if i == 0 else f"{n} = {n}.flatten({i}, {i + 1})"
        for n, i in (spec.get("flat") or {}).items()
    ]
    lines += [
        f"{n} = torch.{v}" if isinstance(v, str) and _DTYPE_NAME.match(v) else f"{n} = {v!r}"
        for n, v in b.get("scalars", {}).items()
    ]
    lines += b["statements"]
    if b.get("unless"):
        lines += [
            f"if {b['unless']}:",
            f"    raise NotImplementedError({_q(spec.get('caller', spec['target']).rsplit('.', 1)[-1] + ' takes another branch here: ' + b['unless'])})",
        ]
    for name, allocation in b.get("allocate", {}).items():
        lines += [f"if {name} is None:", f"    {name} = {allocation}"]
    lines += b["calls"]
    lines.append("return {" + ", ".join(f'"{o}": {o}' for o in outputs) + "}")
    # a caller that is a method replays its statements on a stand-in of its self
    caller_dotted = spec.get("caller", spec["target"])
    qualname = caller_dotted[len(b["module"]) + 1 :] if caller_dotted.startswith(b["module"] + ".") else ""
    owner_todos: list[str] = []
    replayed = "\n".join(lines)
    if "." in qualname and "self" in {n.id for n in ast.walk(ast.parse(replayed)) if isinstance(n, ast.Name)}:
        owner_cls = qualname.split(".", 1)[0]
        reads = _self_reads(ast.parse(replayed), "self")
        given = dict(b.get("owner") or {})
        owner_lines, owner_todos = _stand_in(b["module"], owner_cls, reads, given)
        b = {**b, "imports": sorted({*b["imports"], owner_cls})}
        replayed = "\n".join([*owner_lines, _rename(replayed, "self", "owner")])
    body = textwrap.indent(replayed, " " * 8)
    when = b.get("when") or "every call"
    imports = ", ".join(b["imports"])
    import_lines = [f"from {b['module']} import {imports}"] if imports else []
    import_lines += [f"from {m} import {', '.join(names)}" for m, names in b.get("imports_from", {}).items()]
    import_lines = sorted(import_lines) or ["import " + b["module"].split(".", 1)[0] + "  # noqa: F401"]
    heading = (
        heading
        or f"What {framework} runs for the stretch: {b['module'].rsplit('.', 1)[-1]}'s own statements, on the branch serving takes"
    )
    caller = spec.get("caller", spec["target"]).rsplit(".", 1)[-1]
    method = method or f"{framework}'s code for the stretch, copied from {caller}"
    method_doc = textwrap.fill(
        f"{method}: nothing reimplemented, nothing added. It runs there when {when}; elsewhere this raises "
        "NotImplementedError.",
        104,
        subsequent_indent=" " * 8,
    )
    return f'''{_LICENSE}
"""{textwrap.fill(heading + ".", 110)}"""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["{cls}"]


class {cls}(OpBaseline):
{FRAMEWORK_CALL}
    def baseline(self, *, {", ".join(inputs)}, {outputs_none}):
        """{method_doc}"""
{"        import torch" + chr(10) + chr(10) if "torch" in body else ""}{_guarded(import_lines, spec)}{_todo_lines(owner_todos)}{body}
'''


def checklist(spec: dict, aklr_root: Path | None = None, schemas: list[Path] | None = None) -> str:
    """The steps after scaffold, each with a command or a file that exists in the checkout `aklr_root` (a step
    whose file the checkout lacks is left out, and said)."""
    framework, contract = spec["framework"], spec["contract"]
    root = aklr_root or Path.cwd()
    rows = spec.get("rows") or []
    small = {
        name: (rows[0] if rows and a.get("var") else 1 if a.get("var") else a["lo"])
        for name, a in spec["axes"].items()
        if "derived" not in a
    }
    dtypes = {name: s["dtype"] for name, s in {**spec["inputs"], **spec["outputs"]}.items()}
    variant = next(iter(spec.get("variants") or {"row_major": None}))
    package = f"aklr/plugins/{framework}/{spec['package']}"
    missing: list[str] = []

    def have(*paths: str) -> list[str]:
        found = [p for p in paths if (root / p).exists()]
        missing.extend(p for p in paths if p not in found)
        return found

    steps = []
    own = list(spec.get("todo") or ["reference.py: the arithmetic, from the math, independent of any kernel"])
    written = root / package / "baseline.py"
    todos = (
        [
            line.split("TODO(baseline):", 1)[1].strip()
            for line in written.read_text().splitlines()
            if "# TODO(baseline):" in line
        ]
        if written.is_file()
        else []
    )
    if todos:
        own.append(
            "baseline.py's TODOs, what the framework's call needs that the spec does not give: "
            + "; ".join(todos)
        )
    if "baseline" in spec:
        own.append(
            "read baseline.py (the caller's statements, copied: the framework's own code, the one opcheck and forge "
            "check a candidate against) and api.py (routes and their derived conditions)"
        )
    else:
        own.append(f"read baseline.py ({framework}'s own call of the target); api.py: _falls_back")
    steps.append("Write what only you know: " + "; ".join(own) + f" (under {package}).")
    cases = have(f"tests/plugins/{framework}/cases.py")
    registry = have("tests/plugins/aiter/provider/test_contracts.py")
    if cases:
        steps.append(
            f"A small Point in {cases[0]}::SMALL_POINTS"
            + (f" ({registry[0]} fails for a contract without one)" if registry else "")
            + f':\n        PointSpec(contract_id="{contract}@1.0", axes={small!r},\n'
            f'                  dtypes={dtypes!r}, attrs={{}}, layout_variant_name="{variant}"),'
        )
    cpu = have(
        "tests/plugins/aiter/provider/test_contracts.py",
        "tests/core/contract/test_fastkey.py",
        "tests/core/contract/test_schema.py",
        f"tests/plugins/{framework}/test_hook.py",
    )
    if cpu:
        steps.append("CPU: pytest " + " ".join(cpu))
    if schemas:
        resolved = root.resolve()
        relative = sorted(
            {
                str(Path(p).resolve().relative_to(resolved))
                if resolved in Path(p).resolve().parents
                else str(p)
                for p in schemas
            }
        )
        dirs = sorted({str(Path(r).parent.parent) for r in relative})
        files = " ".join(f"{d}/*/*.json" for d in dirs) if len(dirs) == 1 else " ".join(relative)
        steps.append(f"CPU: python -m aklr validate --validators audit {files}")
        steps.append(
            f"GPU, {framework}'s image (fuse_kernel/gpu_task.sh run): python3 -m fuse_kernel opcheck --schema {relative[0]}"
            + (f" --rows {','.join(map(str, rows))}" if rows else "")
            + ": the baseline and the starting kernel right against the reference, and their times; then "
            f"python -m aklr validate --validators audit,bench --out <a directory outside the tree> {files} "
            "(the starting kernel is the framework's own code: about 1.0x; its measured values stay out of the tree)"
        )
    steps.append(
        "Serve the model once with the route and no measured kernel, AKLR_TRACE=all AKLR_EXPORT=1 "
        "AKLR_EXPORT_DIR=<dir> (serve_trace.sh --profile 0 --env ...): `python3 -m fuse_kernel served <log>` must show "
        f"the route{'s' if 'prologue' in spec else ''} called and {contract}'s points at the served rows; "
        "`python -m aklr export --from <dir> --to <dir> --language <the kernel's>` writes the scenarios it saw."
    )
    steps.append(
        "The kernel from the starting one (fuse-kernel skill, steps 7-9), then the route in serving (step 10)."
    )
    text = "Next, in this order (each step's check before the next):\n" + "\n".join(
        f" {i}. {step}" for i, step in enumerate(steps, 1)
    )
    if missing:
        text += f"\n(steps left out: {', '.join(sorted(set(missing)))} not in {root})"
    return text + "\n"


def kernel_defaults(aklr_root: Path, framework: str, language: str) -> tuple[list, dict]:
    """The `targets` and `requires` most schema files of the framework's plugin in that language carry."""
    seen: dict[str, int] = {}
    for path in sorted((aklr_root / "aklr" / "plugins" / framework).glob(f"**/impls/{language}/*/*.json"))[
        :400
    ]:
        try:
            kernel = json.loads(path.read_text()).get("kernel", {})
        except (OSError, ValueError):
            continue
        key = json.dumps([kernel.get("targets"), kernel.get("requires")])
        seen[key] = seen.get(key, 0) + 1
    if not seen:
        return [{"arch": "gfx950", "hardware": "MI355X"}], {}
    targets, requires = json.loads(max(seen, key=seen.get))
    return targets or [{"arch": "gfx950", "hardware": "MI355X"}], requires or {}


_LANGUAGES = {"gluon": "triton"}

_SCHEMAS = r"""
import json, sys
from pathlib import Path
from aklr.core.contract.locate import op_dir
from aklr.core.contract.registry import ContractRegistry
from aklr.core.contract.spec import PointSpec, SourceFile
job = json.load(sys.stdin)
contract = ContractRegistry.default().get(job["contract_id"])
kernel_dir = Path(job["kernel_dir"])
sources = [SourceFile(path=f.name, content=f.read_text(encoding="utf-8")) for f in sorted(kernel_dir.glob("*.py"))]
kernel = {"language": job["language"], "targets": job["targets"], "entry_point": "kernel.py::run",
          "requires": job["requires"], "sources": sources, **({"author": job["author"]} if job.get("author") else {})}
def at(axes):  # each var axis that follows the rows, at these rows; a pool of any size at its drawn rows
    for name, rows in job.get("draws", {}).items():
        axes.setdefault(name, rows)
    for name, text in job.get("equals", {}).items():
        axes[name] = eval(text, {"__builtins__": {}, "ceil_div": lambda a, b: -(-a // b)}, dict(axes))
    return axes
for point in job["points"]:
    base = PointSpec(contract_id=job["contract_id"], axes=at({**point["axes"], job["row_axis"]: job["rows"][0]}),
                     dtypes=point.get("dtypes", job["dtypes"]), attrs=point.get("attrs", {}),
                     layout_variant_name=point.get("layout_variant", "row_major"))
    workloads = [contract.workload_for(base.model_copy(update={"axes": at({**base.axes, job["row_axis"]: r})}),
                                       point.get("scalars", {}))
                 for r in job["rows"]]
    schema = contract.narrow(base, workloads=workloads, kernel=kernel)
    path = op_dir(contract.op_package) / schema.relative_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(schema.schema_text(), encoding="utf-8")
    print(path.resolve())
"""


def write_schemas(spec: dict, aklr_root: Path, author: str = "") -> list[Path]:
    """A schema file a point of the spec, a workload a row count, the kernel in spec["kernel_dir"]: made by AKLR's
    own code, imported from `aklr_root` in a subprocess (torch and the checkout's dependencies needed). A point may
    carry its attrs and its tensors' dtypes (scaffold --whole-layer's do), its layout variant (default
    row_major: a framework's tensors in another layout, its weights shuffled, need theirs) and its scalars' served
    values (`"scalars": {"softmax_scale": 0.0884}`; a scalar left out takes its default, 1.0 for one with none)."""
    for key in ("points", "rows", "kernel_dir", "language"):
        if not spec.get(key):
            raise SpecError(f"schemas need the spec's {key!r}")
    # AKLR files a Gluon kernel as a Triton one (Gluon is Triton's): its schemas' language
    language = _LANGUAGES.get(spec["language"], spec["language"])
    targets, requires = kernel_defaults(aklr_root, spec["framework"], language)
    # a kernel that imports more than the plugin's usual (a carried package's aiter helpers) names it in the spec
    targets, requires = spec.get("targets") or targets, spec.get("requires") or requires
    job = {
        "contract_id": f"{spec['contract']}@1.0",
        "kernel_dir": spec["kernel_dir"],
        "language": language,
        "targets": targets,
        "requires": requires,
        "author": author,
        "points": spec["points"],
        "rows": spec["rows"],
        "row_axis": spec.get("row_axis", "n_tokens"),
        # the var axes that follow the rows: each workload's value of them too
        "equals": {n: a["equals"] for n, a in spec.get("axes", {}).items() if "equals" in a},
        "draws": {n: a["draw"] for n, a in spec.get("axes", {}).items() if "draw" in a},
        "dtypes": {
            name: s["dtype"] for name, s in {**spec.get("inputs", {}), **spec.get("outputs", {})}.items()
        },
    }
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(aklr_root), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run(
        [sys.executable, "-c", _SCHEMAS],
        input=json.dumps(job),
        cwd=aklr_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        hint = (
            ": a scenario's name (the contract, then each constant axis with its value) passes the file system's 255 "
            "characters; shorter axis names in the spec and the contract, or the axes kept apart merged"
            if "File name too long" in done.stderr
            else ""
        )
        raise SpecError(
            f"AKLR could not write the schemas: {done.stderr.strip().splitlines()[-1:] or done.returncode}{hint}"
        )
    return [Path(line) for line in done.stdout.splitlines() if line.strip()]


def waiting(spec: dict, contract: Path | None = None) -> list[str]:
    """The index inputs whose distribution the author has still to pick (scaffold --from-trace's `index`): none once
    the package's `contract` names no TODO_INDEX_DISTRIBUTION (nor a byte input's TODO_BYTES_DISTRIBUTION)."""
    marked = [n for n, s in spec.get("inputs", {}).items() if "index" in s]
    if marked and contract is not None and contract.is_file():
        if not re.search(r"TODO_(INDEX|BYTES)_DISTRIBUTION", contract.read_text()):
            return []
    return marked


def package_dir(spec: dict, aklr_root: Path) -> Path:
    """The route package's directory in the checkout."""
    return Path(aklr_root) / "aklr" / "plugins" / spec["framework"] / spec["package"]


def write(spec_path: Path, source_root: Path, aklr_root: Path, force: bool = False) -> list[Path]:
    spec = json.loads(spec_path.read_text())
    prologue = None
    if "prologue" in spec:
        p = spec["prologue"]
        prologue = resolve(
            source_root,
            {
                "target": p["callee"],
                **({"defined_in": p["defined_in"]} if "defined_in" in p else {}),
                "source_extra": spec.get("source_extra") or {},
            },
        )
    files = render(spec, resolve(source_root, spec), prologue)
    paths = [aklr_root / relative for relative in files]
    existing = [str(p) for p in paths if p.exists()]
    if existing and not force:
        raise SpecError(f"already there (use --force): {', '.join(existing)}")
    plugin = aklr_root / "aklr" / "plugins" / spec["framework"]
    for path, text in zip(paths, files.values()):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        for parent in path.parents:  # a directory the plugin did not have yet is a package too
            if parent == plugin or plugin not in parent.parents:
                break
            if not (parent / "__init__.py").exists():
                (parent / "__init__.py").write_text("")
                paths.append(parent / "__init__.py")
    if shutil.which("ruff"):  # the repository's formatter wraps the long lines; without it pre-commit will
        subprocess.run(["ruff", "format", "-q", *map(str, paths)], cwd=aklr_root, check=False)
    return paths

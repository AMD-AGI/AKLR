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
into what the target returns. Scalars, attrs and optional tensors are not generated: add them to contract.py by
hand (an integer scalar needs `default=`).
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import textwrap
from dataclasses import dataclass
from pathlib import Path

_LICENSE = "# SPDX-License-Identifier: MIT\n# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.\n"
_SEMANTICS = {"FiniteDistribution", "LogUniformDistribution", "DType"}


class SpecError(ValueError):
    pass


@dataclass(frozen=True)
class Target:
    module: str  # the dotted module that defines it
    qualname: str  # function, or Class.method
    parameters: str  # its parameter list as source, annotations dropped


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
            for arg in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if arg is not None:
                    arg.annotation = None
            return Target(".".join(parts[:cut]), ".".join(parts[cut:]), ast.unparse(arguments))
    raise SpecError(f"{dotted}: no module of it under {source_root}")


def resolve(source_root: Path, spec: dict) -> Target:
    """The spec's target. With "defined_in" (the function's definition, when "target" is a name another module
    imports), the signature is the definition's and the route still replaces the binding "target" names: that
    is the one the caller looks up, and a route on the definition would install and never be called."""
    if "defined_in" not in spec:
        return target_of(source_root, spec["target"])
    module, _, name = spec["target"].rpartition(".")
    return Target(module, name, target_of(source_root, spec["defined_in"]).parameters)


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


def _tensor(name: str, spec: dict, output: bool, imports: set[str]) -> str:
    lines = [
        f'"{name}": TensorSpec(',
        f"    description={_q(spec['doc'])},",
        f"    shape={_q(tuple(spec['shape']))},",
        f"    dtype=DTypeSpec(any_of=({_dtype(spec['dtype'])},)),",
    ]
    if output:
        bound = spec.get("bound", "tolerance")
        if bound == "tolerance":
            imports.add("tolerance")
            lines.append(f"    error_bounds=tolerance({_dtype(spec['dtype'])}),")
        else:
            imports.add(bound)
            lines.append(f"    error_bounds={bound},")
    else:
        if "log_uniform" in spec:
            lo, hi = spec["log_uniform"]
            lines.append(f'    distribution=LogUniformDistribution(log2_lo="{lo}", log2_hi="{hi}"),')
            imports.add("LogUniformDistribution")
        else:
            lines.append("    distribution=FiniteDistribution(),")
            imports.add("FiniteDistribution")
        if "lifetime" in spec:
            lines.append(f"    lifetime={_q(spec['lifetime'])},")
    return "\n".join(lines + ["),"])


def _axis(name: str, spec: dict) -> str:
    if "derived" in spec:
        return f'"{name}": derived_axis({_q(spec["doc"])}, {_q(spec["derived"])}),'
    extra = (", is_var=True" if spec.get("var") else "") + (
        f", multiple_of={spec['multiple_of']}" if "multiple_of" in spec else ""
    )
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


def render(spec: dict, target: Target) -> dict[str, str]:
    """The package's files, by path relative to the checkout."""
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
    package = f"aklr/plugins/{framework}/{spec['package']}"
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
    tensors = "\n".join(_tensor(n, s, False, imports) for n, s in spec["inputs"].items())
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
    title = re.split(r":|[.](?=\s|$)", spec["description"])[
        0
    ]  # the first clause; a decimal point is not its end
    contract_py = f'''{_LICENSE}
"""{title}: the stretch of {target.qualname} that AKLR runs as one op."""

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

{constant} = OpContract(
    contract_id="{contract}@1.0",
    description={_q(spec["description"])},
    op_type="{op_type}",
    axes={{
{textwrap.indent(chr(10).join(_axis(n, a) for n, a in spec["axes"].items()), "        ")}
    }},
    inputs={{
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
    outputs_none = ", ".join(f"{name}=None" for name in outputs)
    baseline_py = f'''{_LICENSE}
"""What {framework} runs for {target.qualname} today."""

from aklr.core.contract.baseline import OpBaseline

__all__ = ["{baseline}"]


class {baseline}(OpBaseline):
    def baseline(self, *, {arguments}, {outputs_none}):
        """The framework's own code for the whole stretch the op replaces: the same functions with the same
        arguments, nothing reimplemented, nothing added. Its signature there:

            {target.qualname.rsplit(".", 1)[-1]}({target.parameters})

        Import the framework inside this method. Raise NotImplementedError for a call the framework does not
        serve this way (a layout it never holds, an output it allocates itself), RuntimeError when the
        framework is not on the path this replays. It is timed inside a CUDA graph: it has to be capturable."""
        from {target.module} import {target.qualname.split(".", 1)[0]}  # noqa: F401

        raise NotImplementedError("call {target.qualname} as {framework} does")  # return {{"{out}": ...}}
'''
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


def checklist(spec: dict) -> str:
    framework, contract = spec["framework"], spec["contract"]
    small = {name: (1 if a.get("var") else a["lo"]) for name, a in spec["axes"].items() if "derived" not in a}
    dtypes = {name: s["dtype"] for name, s in {**spec["inputs"], **spec["outputs"]}.items()}
    variant = next(iter(spec.get("variants") or {"row_major": None}))
    return f"""\
Next, in this order (each step's check before the next):
 1. reference.py: the arithmetic. baseline.py: {framework}'s own call. api.py: _falls_back.
 2. A small Point in tests/plugins/{framework}/cases.py::SMALL_POINTS (and the contract id in GFX950_CONTRACT_IDS
    when the baseline needs gfx950):
        PointSpec(contract_id="{contract}@1.0", axes={small!r},
                  dtypes={dtypes!r}, attrs={{}}, layout_variant_name="{variant}"),
    then: AKLR_UPDATE_NAMES=1 pytest tests/plugins/aiter/provider/test_contracts.py
 3. CPU: pytest tests/plugins/aiter/provider/test_contracts.py tests/core/contract/test_fastkey.py \\
              tests/core/contract/test_schema.py tests/plugins/{framework}/test_hook.py
 4. GPU, {framework}'s image: pytest tests/plugins/{framework}/test_reference.py -k {contract}   (baseline against reference)
 5. Serve the model once with the route installed and no kernel, AKLR_TRACE=all AKLR_EXPORT=1 AKLR_EXPORT_DIR=<dir>:
    `python3 -m fuse_kernel served <log>` must show the route called (reason no_schema) with the op's points;
    `python -m aklr export --from <dir> --to <dir> --language flydsl` writes the scenarios and row counts it saw.
 6. The kernel (fuse-kernel skill, steps 7-9), then the route in serving (step 10).
"""


def write(spec_path: Path, source_root: Path, aklr_root: Path, force: bool = False) -> list[Path]:
    spec = json.loads(spec_path.read_text())
    files = render(spec, resolve(source_root, spec))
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

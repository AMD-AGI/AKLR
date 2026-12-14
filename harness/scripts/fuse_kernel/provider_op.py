"""A library's function as an op of AKLR's provider for that library (`scaffold --from-trace ... --provider`), where a
route on it breaks the rule the framework's hook states (hook_rule): the package under
`aklr/plugins/<library>/provider/<op_type>/` (contract, reference stub, baseline calling the library's function as the
framework calls it, the api function, and a selector stub where the library's plugin interface routes the function),
and its schemas once its index inputs have their distributions. No framework route.

A provider op is served only for the calls the library's plugin interface (`<library>.plugin`, aiter's) hands its
providers: the functions it routes (`@route(op=...)`). `route_on_path` looks for one on the way from the function the
framework calls down to the kernel; with none, the op can be validated and timed, and serves nothing, which the report
says.
"""

from __future__ import annotations

import ast
import json
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

from . import entry, scaffold

_WORD = re.compile(r"[a-z0-9]+")


def declared_routes(source: entry.Source, package: str) -> list[dict]:
    """Every function `package` routes through its plugin interface: {"op", "version", "function"}."""
    found = []
    root = source.roots.get(package)
    if root is None:
        return found
    for path in sorted((root / package).rglob("*.py")):
        text = source.text(path)
        if "op=" not in text:
            continue
        module = source.module_of(path)
        for node, parents, qual in entry._functions(source.tree(path)):
            op = entry.plugin_op(source, entry.Def(module, qual, path, node, tuple(parents)))
            if op is None:
                continue
            version = 1
            for decorator in node.decorator_list:
                for k in getattr(decorator, "keywords", []):
                    if k.arg == "version" and isinstance(k.value, ast.Constant):
                        version = k.value.value
            found.append({"op": op, "version": version, "function": f"{module}.{qual}"})
    return found


def route_on_path(source: entry.Source, chosen: entry.Entry) -> dict:
    """Whether the library routes a function on the way from the one the framework calls (`chosen.callee`) down to
    the kernel's launcher, and which: {"library", "interface" (whether it has a plugin module), "route" (the first
    one: op, version, function, its parameters), "path", "declared" (how many it routes), "nearest" (routed ops
    sharing the most words with the callee's name, by name only)}."""
    library = chosen.callee.module.split(".", 1)[0]
    path = [chosen.callee, *(hop.callee for hop in chosen.down)]
    interface = source.path_of(f"{library}.plugin") is not None
    route = None
    for function in path:
        op = entry.plugin_op(source, function)
        if op is not None:
            version = next(
                (
                    k.value.value
                    for d in function.node.decorator_list
                    for k in getattr(d, "keywords", [])
                    if k.arg == "version" and isinstance(k.value, ast.Constant)
                ),
                1,
            )
            route = {"op": op, "version": version, "function": function.dotted, **_parameters(function.node)}
            break
    declared = declared_routes(source, library) if interface else []
    words = set(_WORD.findall(chosen.callee.name.lower()))
    shared = sorted(
        ((len(words & set(_WORD.findall(r["op"]))), r["op"]) for r in declared),
        key=lambda x: (-x[0], x[1]),
    )
    return {
        "library": library,
        "interface": interface,
        "route": route,
        "path": [f.dotted for f in path],
        "declared": len(declared),
        "nearest": [op for n, op in shared if n >= 2][:3] if not route else [],
    }


def _parameters(function: ast.FunctionDef) -> dict:
    a = function.args
    return {
        "positional": [p.arg for p in (*a.posonlyargs, *a.args)],
        "keyword": [p.arg for p in a.kwonlyargs],
        "variadic": bool(a.vararg or a.kwarg),
    }


def lines(found: dict) -> list[str]:
    """The report's lines on the library's routes for the function."""
    library, route = found["library"], found["route"]
    if not found["interface"]:
        return [
            f"provider: {library} has no plugin interface ({library}.plugin): an AKLR provider op of "
            f"{found['path'][0]} is served no call"
        ]
    if route:
        return [
            f"provider: {library}.plugin routes {route['function']} as op {route['op']!r} (version "
            f"{route['version']}): --provider writes AKLR's provider op of it, with a selector for that op"
        ]
    tail = f"; by name only, the nearest it routes: {', '.join(found['nearest'])}" if found["nearest"] else ""
    return [
        f"provider: {library}.plugin has no route for {found['path'][0]} or any function down to its kernel "
        f"({' -> '.join(p.rsplit('.', 1)[-1] for p in found['path'])}): a provider op of it is served no call "
        f"({library} routes {found['declared']} function{'s' if found['declared'] != 1 else ''}, none on this path{tail}); "
        "--provider still writes the op, to validate and time"
    ]


def op_type_of(spec: dict, package: str = "") -> str:
    """The provider op's package name: `--package`'s last part, else the contract's name."""
    return (package or spec["contract"]).rsplit("/", 1)[-1]


def render(spec: dict, target: scaffold.Target, op_type: str, found: dict) -> dict[str, str]:
    """The provider op package's files, by path relative to the checkout."""
    library = found["library"]
    root = f"aklr/plugins/{library}/provider"
    package = f"{root}/{op_type}"
    module = package.replace("/", ".")
    contract, constant = spec["contract"], spec["contract"].upper()
    function = spec["target"]
    short = function.rsplit(".", 1)[-1]
    caller = spec.get("caller", "")
    files = scaffold.render(
        {**spec, "package": op_type},
        target,
        root=root,
        title=f"{library}'s {short}, as {spec['framework']}'s {caller.rsplit('.', 1)[-1]} calls it, as an op of "
        f"AKLR's {library} provider",
    )
    if "baseline" in spec:
        files[f"{package}/baseline.py"] = scaffold._baseline_stretch(
            spec,
            target,
            scaffold._class_name(contract, "Baseline"),
            heading=f"What {library} runs for {contract}: its {short} itself, called with what "
            f"{spec['framework']}'s {caller.rsplit('.', 1)[-1]} passes it (its statements before the call copied)",
            method=f"{library}'s {short} with the arguments {spec['framework']}'s {caller.rsplit('.', 1)[-1]} passes "
            "it, its statements before the call copied",
        )
    inputs, outputs = list(spec["inputs"]), list(spec["outputs"])
    outputs_none = ", ".join(f"{name}=None" for name in outputs)
    route = found["route"]
    where = ((spec.get("hook") or {}).get("rule") or {}).get(
        "where"
    ) or f"the {spec['framework']} plugin's hook"
    served = (
        f"{library}.plugin routes it as {route['op']!r}: selector.py answers {library}'s calls"
        if route
        else f"{library}.plugin has no route for it: no call reaches the op until {library} routes {short}"
    )
    doc = textwrap.fill(
        f"{contract}: {library}'s {short} as an op of AKLR's {library} provider; {served}. No framework route: a "
        f"route on {short} would replace {library}'s function ({where}).",
        110,
    )
    files[f"{package}/api.py"] = f'''{scaffold._LICENSE}
"""{doc}"""

from __future__ import annotations

from aklr.core.runtime.dispatch import api
from {module}.contract import {constant}

__all__ = ["{contract}"]


@api({constant})
def {contract}({", ".join(inputs)}, {outputs_none}): ...
'''
    if (
        route
    ):  # the op's inputs from the routed function's parameters, where it is the one the framework calls
        same = route["function"] in (function, spec.get("defined_in"))
        files[f"{package}/selector.py"] = _selector(spec, route, module, short, mapped=same)
    return files


def _selector(spec: dict, route: dict, module: str, short: str, mapped: bool = True) -> str:
    """selector.py: the routed op's selector, declining every call until its checks are written."""
    contract = spec["contract"]
    op, version = route["op"], route["version"]
    name = re.sub(r"\W", "_", op)
    positional, keyword = route["positional"], route["keyword"]
    if route["variadic"]:
        unpack = (
            f"# TODO(selector): {route['function']} takes *args or **kwargs: unpack args and kwargs by hand"
        )
    else:
        unpack = (
            f"({', '.join(positional)}{',' if len(positional) == 1 else ''}) = args" if positional else ""
        )
        unpack += "".join(f'\n{k} = kwargs["{k}"]' for k in keyword)
    params = ", ".join([*positional, *(f"{k}=None" for k in keyword)])
    if mapped:
        call = ", ".join(
            [f"{i}={e}" for i, e in spec["call"].items()]
            + [f"{o}={e}" for o, e in (spec.get("out") or {}).items()]
        )
    else:
        call = (
            f"...  # TODO(selector): the op's inputs from {route['function'].rsplit('.', 1)[-1]}'s parameters"
        )
    returns = spec.get("returns") or ""
    # the values every call passes that the op assumes (scaffold --from-trace's `pinned`)
    pinned = {p: v for p, v in (spec.get("pinned") or {}).items() if mapped and p in [*positional, *keyword]}
    pins = "".join(
        f"    if {scaffold._pinned_test(p, v)}:  # the op assumes {p}={v!r}\n        return None\n"
        for p, v in pinned.items()
    )
    run = (
        f"    served({contract}({call}))\n    return None  # {short} writes its outputs in place"
        if returns == "None"
        else f"    return served({contract}({call}))  # TODO(selector): what {short} returns"
    )
    text = f'''{scaffold._LICENSE}
"""{route["function"].split(".", 1)[0]}'s ``{op}`` (``{route["function"]}``) served by AKLR's ``{contract}``. The
selector declines every call until it checks what the contract takes."""

from __future__ import annotations

from aklr.plugins.{module.split(".")[2]}.provider._base import offer, selector, served  # noqa: F401 (offer: once checked)
from {module}.api import {contract}


@selector("{op}", version={version})
def _select_{name}(args, kwargs):
{textwrap.indent(unpack, "    ") if unpack else "    pass"}
{pins}    # TODO(selector): decline (return None) every call the contract does not take: a dtype, shape or layout it does
    # not declare, a parameter away from the value the contract assumes; then
    # return offer({contract}.serving({call}), _run_{name})
    return None


def _run_{name}({params}):
{run}
'''
    return text


def write(
    spec_path: Path,
    source_root: Path,
    aklr_root: Path,
    package: str = "",
    force: bool = False,
    schemas_only: bool = False,
    author: str = "",
) -> tuple[list[Path], list[Path], list[str]]:
    """The provider op's package under `aklr_root` (unless `schemas_only`), and its schemas where its points, kernel
    and index inputs' distributions allow: (files written, schemas written, notes)."""
    spec = json.loads(spec_path.read_text())
    hook = spec.get("hook") or {}
    found = hook.get("provider")
    if not found:
        raise scaffold.SpecError(
            f"{spec['target']} is not a function of a library AKLR serves through a provider: --provider takes a "
            "spec whose target is one (scaffold --from-trace notes it under hook.provider)"
        )
    op_type = (spec.get("provider_op") or {}).get("op_type") or op_type_of(spec, package)
    library = found["library"]
    target = scaffold.resolve(source_root, spec)
    files = render(spec, target, op_type, found)
    paths = [aklr_root / relative for relative in files]
    notes: list[str] = []
    if not schemas_only:
        plugins = aklr_root / "aklr" / "plugins"
        taken = [
            p.parent
            for p in plugins.rglob("contract.py")
            if p.parent.name == op_type and p.parent != paths[0].parent
        ]
        if taken:
            raise scaffold.SpecError(
                f"op_type {op_type!r} is taken: {taken[0]} (give another with --package)"
            )
        existing = [str(p) for p in paths if p.exists()]
        if existing and not force:
            raise scaffold.SpecError(f"already there (use --force): {', '.join(existing)}")
        for path, text in zip(paths, files.values()):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        if shutil.which("ruff"):
            subprocess.run(["ruff", "format", "-q", *map(str, paths)], cwd=aklr_root, check=False)
        spec["provider_op"] = {"op_type": op_type, "package": str(paths[0].parent.relative_to(aklr_root))}
        spec_path.write_text(json.dumps(spec, indent=1) + "\n")
        if not found["route"]:
            notes.append(
                f"{library}.plugin has no route for {spec['target']}: the provider op is served no call (it validates "
                "and times)"
            )
    waiting = scaffold.waiting(spec, paths[0].parent / "contract.py")
    schemas: list[Path] = []
    if waiting:
        notes.append(
            f"no schemas yet: {', '.join(waiting)} wait for their distributions (contract.py, TODO(index)); then "
            f"python3 -m fuse_kernel scaffold {spec_path} --source {source_root} --provider --schemas-only --aklr "
            f"{aklr_root}"
        )
    elif spec.get("points") and spec.get("kernel_dir"):
        try:
            schemas = scaffold.write_schemas({**spec, "framework": library}, aklr_root, author)
        except scaffold.SpecError as error:
            notes.append(f"no schemas: {error}")
    return [] if schemas_only else paths, schemas, notes

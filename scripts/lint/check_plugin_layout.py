# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Check that the directories under aklr/plugins are laid out by the rules of aklr/plugins/README.md,
section 2. Some rules are every module's, and one is a module's own:

1. The engines and modules are those of MODULES: no directory is another engine's or another module's.
2. A module's own rule, for the directories under it, its units. MODULES has each module's; one that has
   set none yet has the default, one_level: a directory under the module is a unit, and has the file the
   module's units declare in, with a declaration.
3. An operator's directory, the one with an operator.py, whatever its module: a package, in no other
   operator's directory, its files .py alone, its directories impls, results, traces and workloads alone,
   and traces and workloads hold .json and .jsonl files, no directory.
4. An operator's kernels and results: impls/<arch>/<id>.json and
   results/<arch>/<machine>/<id>.results.json, the arch and machine of those aklr/core/platform/device.py
   lists, the id 8 hex digits and no other kernel's, results of a kernel that is there.

A file right in aklr/plugins, in an engine's directory or in a module's is the framework's, and not looked
at. Only the files git tracks are, and nothing is imported, of AKLR or of an engine: what takes an engine
to tell, the plugin checks when it loads.

Usage: python3 scripts/lint/check_plugin_layout.py
"""

import ast
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PLUGINS = "aklr/plugins"
RULES = f"{PLUGINS}/README.md"  # where the rules are written: section 2
OPERATORS = "aklr/core/README.md"  # where an operator's directory, kernels and results are written
DEVICES = "aklr/core/platform/device.py"  # where Arch, Machine and each machine's arch are written
DECLARING = "operator.py"
DATA = ("impls", "results", "traces", "workloads")  # the directories of an operator's
RECORDS = (".json", ".jsonl")  # what traces and workloads hold
MODEL_FILES = ("__init__.py", "spec.py", "draft.py", "check.py")  # blocks_alone: a model's own files
KERNEL_FILE = re.compile(r"([0-9a-f]{8})\.json")
RESULTS_FILE = re.compile(r"([0-9a-f]{8})\.results\.json")

Parts = tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class Module:
    """A module, and its own rule for the directories under it."""

    unit: str  # what a directory under it is: "operator", an operator's directory, or "model", a model's
    declares_in: str  # the file of a unit that declares what the unit takes over
    declares_with: str  # the decorator or function it declares with
    layout: str = "one_level"  # the module's rule: a key of LAYOUTS
    namespace: str = ""  # by_source_file: what a target/path starts with; the rest is the engine's file
    path_arg: str = "target"  # by_source_file: keyword argument naming the engine's file ("target" or "path")


# Every module, by its directory. A new one is agreed first (RULES, section 5); the change check lists
# them too, .github/scripts/check_changes.py.
MODULES = {
    f"{PLUGINS}/aiter": Module(
        unit="operator",
        declares_in="operator.py",
        declares_with="aiter_op",
        layout="by_source_file",
        namespace="aiter/",
        path_arg="path",
    ),
    f"{PLUGINS}/sglang/kernels": Module(
        unit="operator",
        declares_in="operator.py",
        declares_with="sgl_kernel",
        layout="by_source_file",
        namespace="sglang.kernels.ops.",
    ),
    f"{PLUGINS}/sglang/layers": Module(
        unit="operator",
        declares_in="layer.py",
        declares_with="sgl_layer",
        layout="by_source_file",
        namespace="sglang.srt.layers.",
    ),
    f"{PLUGINS}/sglang/models": Module(unit="model", declares_in="model.py", declares_with="sgl_model"),
    f"{PLUGINS}/sglang/monokernels": Module(
        unit="model", declares_in="__init__.py", declares_with="sgl_monokernel", layout="blocks_alone"
    ),
    f"{PLUGINS}/vllm/custom_ops": Module(
        unit="operator", declares_in="custom_op.py", declares_with="vllm_custom_op"
    ),
    f"{PLUGINS}/vllm/pluggable_layers": Module(
        unit="operator", declares_in="pluggable_layer.py", declares_with="vllm_pluggable_layer"
    ),
    f"{PLUGINS}/vllm/models": Module(unit="model", declares_in="model.py", declares_with="vllm_model"),
}


def declarations(tree: ast.Module, name: str) -> list[tuple[ast.ClassDef | None, ast.Call]]:
    """Read what a file declares with a module's decorator or function, at whatever depth: a declaration
    may be under an `if` on the engine's version.

    Args:
        tree: The file, parsed.
        name: The decorator's or function's name. The file may import it as another.

    Returns:
        For each declaration, the class it is written above, None for a call that is no decorator; and
        the call.
    """
    names = {name} | {
        item.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for item in node.names
        if item.name == name and item.asname
    }
    above = {
        id(call): node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        for call in node.decorator_list
    }
    return [
        (above.get(id(node)), node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", getattr(node.func, "attr", None)) in names
    ]


def known_machines(source: str) -> dict[str, str]:
    """Read the machines AKLR knows from the text of aklr/core/platform/device.py.

    Args:
        source: The file's text: its classes Arch and Machine, and _ARCH_OF, each machine's arch.

    Returns:
        The arch of each machine, both as a directory names them: {"MI355X": "gfx950", ...}.

    Raises:
        ValueError: The file is not written that way any more.
    """
    tree = ast.parse(source)
    values = {
        f"{node.name}.{member.targets[0].id}": member.value.value
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in ("Arch", "Machine")
        for member in node.body
        if isinstance(member, ast.Assign)
        and isinstance(member.targets[0], ast.Name)
        and isinstance(member.value, ast.Constant)
    }
    tables = [
        node.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Dict)
        and getattr(node.targets[0], "id", None) == "_ARCH_OF"
    ]
    try:
        (table,) = tables
        machines = {
            values[ast.unparse(machine)]: values[ast.unparse(arch)]
            for machine, arch in zip(table.keys, table.values, strict=True)
            if machine is not None
        }
    except (KeyError, ValueError) as error:
        raise ValueError(f"{DEVICES}: Arch, Machine and _ARCH_OF are not as this check reads them") from error
    if not machines:
        raise ValueError(f"{DEVICES}: _ARCH_OF names no machine")
    return machines


def _path(*parts: str) -> str:
    return "/".join(parts)


def _module_of(file: str) -> str | None:
    """The module a file is in; None for one in none."""
    return next((module for module in MODULES if file.startswith(f"{module}/")), None)


def _skeleton(files: list[str]) -> list[str]:
    """Rule 1: what is wrong with the directories that are no module's."""
    engines = {module.removeprefix(f"{PLUGINS}/").split("/")[0] for module in MODULES}
    found = []
    for file in files:
        parts = file.removeprefix(f"{PLUGINS}/").split("/")
        if _module_of(file) is not None or len(parts) == 1:
            continue
        if parts[0] not in engines:
            found.append(f"{_path(PLUGINS, parts[0])}/: not an engine's directory: see {RULES}")
        elif len(parts) > 2:
            found.append(
                f"{_path(PLUGINS, *parts[:2])}/: not a module. A new module is agreed first: see {RULES}"
            )
    return list(dict.fromkeys(found))


def _in_data(directory: Parts, operators: set[Parts]) -> bool:
    return any(directory[:depth] in operators and directory[depth] in DATA for depth in range(len(directory)))


def _operator_directories(files: list[Parts]) -> set[Parts]:
    """The directories with an operator.py, but those inside an operator's data."""
    operators: set[Parts] = set()
    for parts in sorted(files, key=len):
        if parts[-1] == DECLARING and not _in_data(parts[:-1], operators):
            operators.add(parts[:-1])
    return operators


def _owner(directory: Parts, operators: set[Parts]) -> Parts | None:
    """The operator's directory a directory is, or is in: the innermost; None for one in none."""
    return next(
        (directory[:depth] for depth in range(len(directory), 0, -1) if directory[:depth] in operators), None
    )


def _one_level(
    module: str, files: list[Parts], operators: set[Parts], read: Callable[[str], str]
) -> list[str]:
    """Rule 2, the default: a directory under the module is a unit, which declares. A unit that is an
    operator's directory is no more than that; a model's is laid out as the model has it.
    """
    spec, tracked, found = MODULES[module], set(files), []
    for unit in sorted({parts[0] for parts in files}):
        declaring = _path(module, unit, spec.declares_in)
        declares = (unit, spec.declares_in) in tracked and _declares(read, declaring, spec.declares_with)
        if not declares:
            found.append(
                f"{_path(module, unit)}/: a directory here has a {spec.declares_in} that declares with"
                f" {spec.declares_with}: see {RULES}"
            )
        if spec.unit == "operator" and (unit,) not in operators:
            found.append(f"{_path(module, unit)}/: a directory here is an operator's: it has no {DECLARING}")
    return found


def _blocks_alone(
    module: str, files: list[Parts], operators: set[Parts], read: Callable[[str], str]
) -> list[str]:
    """Rule 2, a module whose models are cut into blocks: the default, and a model's directory holds
    MODEL_FILES and its blocks, each an operator's directory, and nothing else. So a kernel is always a
    block's, and is evaluated.
    """
    found = _one_level(module, files, operators, read)
    for model, name, *below in files:
        if below and (model, name) not in operators:
            found.append(
                f"{_path(module, model, name)}/: a directory of a model is a block's: it has no {DECLARING}:"
                f" see {module}/README.md"
            )
        elif not below and name not in MODEL_FILES:
            found.append(
                f"{_path(module, model, name)}: a model's directory holds {', '.join(MODEL_FILES)} and its"
                f" blocks' directories alone: see {module}/README.md"
            )
    return list(dict.fromkeys(found))


def _declares(read: Callable[[str], str], file: str, name: str) -> bool:
    try:
        return bool(declarations(ast.parse(read(file)), name))
    except SyntaxError:
        return False


def _by_source_file(
    module: str, files: list[Parts], operators: set[Parts], read: Callable[[str], str]
) -> list[str]:
    """Rule 2, a module laid out by the engine's source files: an operator's directory is what follows
    the namespace in a target it declares, less the last name, so the engine's file that defines what
    is taken over. It has the file the module's units declare in. A directory on the way to an
    operator's holds an __init__.py alone, and no other directory is there.
    """
    spec, tracked, found = MODULES[module], set(files), []
    for parts in files:
        directory = parts[:-1]
        if directory in operators or _in_data(directory, operators):
            continue
        on_the_way = any(operator[: len(directory)] == directory for operator in operators)
        if parts[-1] != "__init__.py" or not on_the_way:
            found.append(
                f"{_path(module, *parts)}: in no operator's directory, which is the one named as the"
                f" engine's file is and has the {DECLARING}: see {module}/README.md"
            )
    for operator in sorted(operators):
        if (*operator, spec.declares_in) in tracked:
            found += _misdeclared(module, operator, read)
        else:
            found.append(
                f"{_path(module, *operator)}/: has no {spec.declares_in}, which declares with"
                f" {spec.declares_with} what the directory takes over: see {module}/README.md"
            )
    return found


def _misdeclared(module: str, operator: Parts, read: Callable[[str], str]) -> list[str]:
    """Report declared targets or paths that do not match the operator's directory."""
    spec = MODULES[module]
    file = _path(module, *operator, spec.declares_in)
    try:
        declared = declarations(ast.parse(read(file)), spec.declares_with)
    except SyntaxError as error:
        return [f"{file}:{error.lineno}: not Python: {error.msg}"]
    if not declared:
        return [f"{file}: declares nothing with {spec.declares_with}"]
    targets: dict[str | None, list[str | None]] = {}
    for cls, call in declared:
        value = next((keyword.value for keyword in call.keywords if keyword.arg == spec.path_arg), None)
        written_out = isinstance(value, ast.Constant) and isinstance(value.value, str)
        targets.setdefault(cls.name if cls else None, []).append(value.value if written_out else None)
    found = []
    for name, its in targets.items():
        written = [target for target in its if target is not None]
        if len(written) < len(its):
            found.append(f"{file}: {name}: write each {spec.path_arg} out as a string")
            continue
        served = [t.removeprefix(spec.namespace) for t in written if t.startswith(spec.namespace)]
        if spec.path_arg == "path":
            homes = [tuple(p.removesuffix(".py").split("/")) for p in served if p.endswith(".py")]
        else:
            homes = [tuple(target.split(".")[:-1]) for target in served]
        if operator not in homes:
            where = [f"{_path(module, *home)}/" for home in homes if home]
            found.append(
                f"{file}: {name} serves {', '.join(written)}, so it is defined in"
                f" {' or '.join(where) or 'no directory here'}"
            )
    return found


LAYOUTS = {"one_level": _one_level, "blocks_alone": _blocks_alone, "by_source_file": _by_source_file}


def _operator_directory(module: str, files: list[Parts], operators: set[Parts]) -> list[str]:
    """Rule 3: what is wrong with what the operators' directories of a module hold."""
    nested = MODULES[module].layout == "by_source_file"  # there its own rule has what is under an operator's
    found = []
    for parts in files:
        owner = _owner(parts[:-1], operators)
        if owner is None:
            continue
        rest, file = parts[len(owner) :], _path(module, *parts)
        if len(rest) == 1:
            if not rest[0].endswith(".py"):
                found.append(f"{file}: an operator's directory holds .py files alone: see {OPERATORS}")
        elif rest[0] in ("traces", "workloads"):
            if len(rest) != 2 or not rest[1].endswith(RECORDS):
                found.append(
                    f"{file}: {rest[0]}/ holds {' and '.join(RECORDS)} files, no directory: see {OPERATORS}"
                )
        elif rest[0] not in DATA and not nested:
            found.append(
                f"{file}: an operator's directory has {', '.join(DATA[:-1])} and {DATA[-1]}, and no other"
                f" directory: see {OPERATORS}"
            )
    if not nested:
        found += [
            f"{_path(module, *operator)}/: an operator's directory is not inside another's: see {OPERATORS}"
            for operator in sorted(operators)
            if any(operator[:depth] in operators for depth in range(1, len(operator)))
        ]
    packages = {operator[:depth] for operator in operators for depth in range(1, len(operator) + 1)}
    found += [
        f"{_path(module, *package)}/: has no __init__.py, so its operators are not found"
        for package in sorted(packages - {parts[:-1] for parts in files if parts[-1] == "__init__.py"})
    ]
    return found


def _kernel_file(file: str, tracked: set[str], machines: dict[str, str]) -> str | None:
    """Rule 4: what is wrong with where a file under an impls/ or a results/ is; None for nothing wrong,
    and for a file under neither.
    """
    parts = file.split("/")
    at = next((index for index, part in enumerate(parts[:-1]) if part in ("impls", "results")), None)
    if at is None:
        return None
    directory, rest = _path(*parts[:at]), parts[at + 1 :]
    if f"{directory}/{DECLARING}" not in tracked:
        return f"{file}: {parts[at]}/ is of an operator's directory: {directory}/ has no {DECLARING}"
    if parts[at] == "impls":
        if len(rest) == 2 and rest[0] in machines.values() and KERNEL_FILE.fullmatch(rest[1]):
            return None
        archs = ", ".join(sorted(set(machines.values())))
        return f"{file}: a kernel is impls/<arch>/<id>.json: the arch one of {archs}, the id 8 hex digits"
    if len(rest) != 3 or machines.get(rest[1]) != rest[0] or not RESULTS_FILE.fullmatch(rest[2]):
        known = ", ".join(sorted(f"{arch}/{machine}" for machine, arch in machines.items()))
        return (
            f"{file}: results are results/<arch>/<machine>/<id>.results.json: the arch and machine one of"
            f" {known}, the id 8 hex digits"
        )
    kernel = f"{directory}/impls/{rest[0]}/{rest[2].removesuffix('.results.json')}.json"
    return None if kernel in tracked else f"{file}: results of no kernel: there is no {kernel}"


def _kernel_files(files: list[str], machines: dict[str, str]) -> list[str]:
    """Rule 4, for every operator under aklr/plugins."""
    tracked = set(files)
    found = [line for file in files if (line := _kernel_file(file, tracked, machines)) is not None]
    kernels = [file for file in files if "/impls/" in file and KERNEL_FILE.fullmatch(file.rpartition("/")[2])]
    count = Counter(file.rpartition("/")[2] for file in kernels)
    found += [
        f"{file}: another kernel has this id: an id is one kernel's in the whole repository"
        for file in kernels
        if count[file.rpartition("/")[2]] > 1
    ]
    return found


def problems(files: list[str], read: Callable[[str], str], machines: dict[str, str]) -> list[str]:
    """Check the layout of aklr/plugins.

    Args:
        files: The repository's files, from its root, with `/` between their parts.
        read: Gives the text of one of those files.
        machines: The arch of each machine AKLR knows, as known_machines gives them.

    Returns:
        A line for each thing wrong, starting with the file or directory it is about.
    """
    files = [file for file in files if file.startswith(f"{PLUGINS}/")]
    found = _skeleton(files)
    for module, spec in MODULES.items():
        inside = [
            tuple(file.removeprefix(f"{module}/").split("/")) for file in files if _module_of(file) == module
        ]
        inside = [parts for parts in inside if len(parts) > 1]  # the module's own files are the framework's
        operators = _operator_directories(inside)
        found += LAYOUTS[spec.layout](module, inside, operators, read)
        found += _operator_directory(module, inside, operators)
    return found + _kernel_files(files, machines)


def main() -> int:
    """Check the repository the command is run in.

    Returns:
        The process exit code: 1 if something is wrong, else 0.
    """
    listed = subprocess.run(["git", "ls-files", "-z", PLUGINS], capture_output=True, text=True, check=True)
    files = [file for file in listed.stdout.split("\0") if file and Path(file).is_file()]
    found = problems(files, lambda file: Path(file).read_text(), known_machines(Path(DEVICES).read_text()))
    for line in found:
        sys.stderr.write(line + "\n")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
